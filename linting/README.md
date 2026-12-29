# Code readability checks

These checks keep the simulator readable. Four are required and run on every push and pull request. A fifth is an advisory review that asks whether a reader can understand one function on its own.

## Quick start

From the repository root, install the [development dependencies](../README.md), then run the same command as CI.

```sh
.venv/bin/python linting/required.py
```

The runner executes every required check even when one fails. The exit code is 0 only when all pass. [CI workflow](../.github/workflows/lint.yml)

## The checks

| Check | Question it answers | Scope |
| --- | --- | --- |
| Python errors | Is a name undefined or an import unused? | **Required.** Ruff scans the repository's Python source and stub files. Each finding gives a file, line and rule. [Ruff configuration](ruff/ruff.toml) |
| Function structure | Can I find the purpose, the inputs and results, and a comment where the reasoning changes? | **Required.** Every function and method under `mrm/` is checked for category prefixes, same-line contracts, units, types, shapes, local axis definitions, and comments at calculations, branches and early exits. Every `physics_` and `_physics_` function also gets an inline math check. [Rule reference](structure/README.md) |
| Folder READMEs | Does each package folder say where things are and which equation each function implements? | **Required.** Every folder under `mrm/` that holds Python needs a `README.md`. It must name each Python file, link each subfolder README, have working links, name only functions that still exist, and name every `physics_` and `solver_` function in the folder. Math uses GitHub's inline and block forms. [Checker](folder_readmes.py) |
| Experiment descriptions | Can I tell what an experiment does from its description? | **Required.** Every experiment YAML under `experiments/` needs a plain-words `meta.description` of at least five words, without code-style names, and must state its full setup instead of inheriting another experiment. [Checker](experiment_descriptions.py) |
| Repository layout | Is every file in a folder that accepts it? | **Required.** Every tracked file must sit in a known folder that accepts its kind, with no stray working files, spaces in names, lower-case Markdown names, files over 5 MB, pictures that no page shows, or tracked files that an ignore rule matches. [Checker and its tables](repository_layout.py) |
| Meaning | What would I still have to work out to understand why this step follows? | **Advisory.** A language model reads one function in isolation, consults related code to verify a suspected gap, and proposes a one-line comment. A human decides which edits to make. [Review standard and examples](semantics/README.md) |

For example, `# handle the zero gain case.` satisfies the required placement rule at an early return, but the reader still needs to know why iteration can stop. In the self-heating equation, zero gain makes the new optical temperature rise zero, so the known temperature already solves the step. The advisory review asks whether the comment gives that reason.

## Commands

Run all of these from the repository root.

| Task | Command |
| --- | --- |
| Count Ruff findings by rule | `.venv/bin/python -m ruff check . --statistics` |
| Check the structure of every package module | `.venv/bin/python -m linting.structure.check` |
| Check the folder READMEs | `.venv/bin/python linting/folder_readmes.py` |
| Check where files sit and how they are named | `.venv/bin/python linting/repository_layout.py` |
| Check the experiment descriptions | `.venv/bin/python linting/experiment_descriptions.py` |
| Print one function with source line numbers | `.venv/bin/python -m linting.semantics.excerpt mrm/plant/selfheat.py solver_ring_temperature` |
| Request an advisory review of that function | `.venv/bin/python -m linting.semantics.model_review mrm/plant/selfheat.py solver_ring_temperature` |
| Score the reviewer on the three calibration examples | `.venv/bin/python -m linting.semantics.model_review --calibrate` |
| Test the linting system itself | `.venv/bin/python -m pytest -q linting/tests` |

To find outstanding required work, save the output of `linting/required.py` to a log and search it for a module path or rule.

## Review the whole package

The advisory review needs an authenticated model command-line tool. The tests use local fixtures and need none.

```sh
.venv/bin/python -m linting.semantics.package_review --output runs/verification-reports-and-replays/semantics
```

- Each JSON report names its source file, function, line and model.
- An interrupted run resumes from completed reports when the source and reviewer still match.
- A response that fails validation records an error and stays eligible for retry. By default the reviewer makes up to two attempts per function.
- Pass a package subdirectory, such as `mrm/calibration`, to review only those modules.
- Add `--status` to count the reviews that match today's code, the outstanding functions and the failed attempts.
- Add `--jobs 4` to review four modules at once.

To use Claude Code as the reviewer, give the full model name. Reports are saved separately from reviews made with the default Codex reviewer. If `claude` is not on your `PATH`, set `CLAUDE_REVIEW_CLI` to its executable.

```sh
.venv/bin/python -m linting.semantics.claude_review --calibrate --model claude-opus-5-5
.venv/bin/python -m linting.semantics.package_review --reviewer claude --model claude-opus-5-5
```

Reviewer accuracy depends on the functions and the model. Treat a finding as a prompt to inspect the code.

## Files

| Path | What it holds |
| --- | --- |
| [required.py](required.py) | Runs the required checks. |
| [ruff/ruff.toml](ruff/ruff.toml) | The two Ruff rules, the Python file types and the exclusions. Ruff also respects repository ignore files and inline suppressions. Archives and generated run outputs are excluded. |
| [structure/rules.toml](structure/rules.toml) | The source directory, category registry and statement limit for the structure check. |
| [structure/check.py](structure/check.py) | The structure checker and its diagnostics. |
| [folder_readmes.py](folder_readmes.py) | The folder README checker. |
| [repository_layout.py](repository_layout.py) | The repository layout checker. Its tables list the folders, the file kinds each accepts, and the naming and size rules. |
| [experiment_descriptions.py](experiment_descriptions.py) | The experiment description checker. |
| [semantics/excerpt.py](semantics/excerpt.py) | Extracts one function and supplies the three calibration examples. |
| [semantics/model_review.py](semantics/model_review.py) | Runs the advisory review with the [reviewer prompt](semantics/REVIEWER_PROMPT.md). |
| [tests/](tests/) | Tests for the required runner, structural rules, runtime annotations and review examples. |
