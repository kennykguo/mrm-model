# how is code readability checked?

the first two stages run on every push and pull request. the third helps a reviewer decide whether a reader can understand one changed function on its own.

| stage | question | scope and result |
| --- | --- | --- |
| 1 · Python errors | is a name undefined or an import unused? | **required.** Ruff scans repository Python source and stub files. each finding gives a file, line and rule. [Ruff configuration](ruff/ruff.toml) |
| 2 · function structure | can i find the purpose, the inputs and results, and a comment where the reasoning changes? | **required.** the checker inspects every function and method recursively under `mrm/`. it checks category prefixes, same-line contracts, units, types, shapes, local axis definitions, and comments at calculations, branches and early exits. [rule reference](structure/README.md) |
| 2b · folder READMEs | does each package folder say where things are and which equation each function implements? | **required.** every folder under `mrm/` that holds Python needs a `README.md`. it must name each Python file, link each subfolder README, resolve its links, name only functions that still exist, and name every `physics_` and `solver_` function defined in the folder. math uses GitHub's inline and block forms. [checker](folder_readmes.py) |
| 3 · meaning | what would i still have to work out to understand why this step follows? | **advisory.** a model reads one selected function in isolation. it consults related code to verify a suspected gap and proposes a one-line comment. a human decides which edits to make. [review instructions and examples](semantics/README.md) |

for example, `# handle the zero gain case.` can satisfy the placement rule at an early return. the reader still needs to know why iteration can stop. in the self-heating equation, zero gain makes the new optical temperature rise zero, so the known temperature already solves the step. stage 3 asks whether the comment gives that reason.

## what should i run?

the required package documentation check includes an inline math rule for every `physics_` and `_physics_` function. it checks calculation comments, local symbols, English names for Greek letters and recognizable chain-rule products. the semantic review checks the meaning of the equations. [physics math rules](structure/README.md)

from the repository root, install the [development dependencies](../README.md#how-do-i-run-the-model), then run the same command as CI.

```sh
.venv/bin/python linting/required.py
```

the runner executes every required check even when one fails. the exit code is 0 only when all pass. [CI workflow](../.github/workflows/lint.yml)

| task | command from the repository root |
| --- | --- |
| count Ruff findings by rule | `.venv/bin/python -m ruff check . --statistics` |
| check every package module | `.venv/bin/python -m linting.structure.check` |
| check the folder READMEs | `.venv/bin/python linting/folder_readmes.py` |
| read one function with source line numbers | `.venv/bin/python -m linting.semantics.excerpt mrm/plant/selfheat.py solver_ring_temperature` |
| request an advisory review of that function | `.venv/bin/python -m linting.semantics.model_review mrm/plant/selfheat.py solver_ring_temperature` |
| score the three calibration examples | `.venv/bin/python -m linting.semantics.model_review --calibrate` |
| test the linting system locally | `.venv/bin/python -m pytest -q linting/tests` |

The live advisory review uses an authenticated CLI. The tests use local fixtures.

## How do I review the whole package?

Run the advisory reviewer from the repository root. Each JSON report identifies its source file, function, line and model. An interrupted run resumes from completed reports when the source and reviewer still match. A response that fails validation records an error and remains eligible for retry.

```sh
.venv/bin/python -m linting.semantics.package_review --output runs/verification-reports-and-replays/semantics
```

Pass a package subdirectory, such as `mrm/calibration`, to review just those modules. Add `--status` to the same command to count completed reviews that match today’s code, outstanding functions and failed attempts. Add `--jobs 4` to review four modules at once. By default the reviewer makes up to two attempts per function and records any persistent errors.

To use Claude Code for the advisory stage, select the transport and the full model name. These commands use Claude for both the isolated reading and the follow-up check. They save reports separately from existing Codex reviews. If `claude` is outside your PATH, set `CLAUDE_REVIEW_CLI` to its executable path.

```sh
.venv/bin/python -m linting.semantics.claude_review --calibrate --model claude-opus-5-5
.venv/bin/python -m linting.semantics.package_review --reviewer claude --model claude-opus-5-5
```

On December 1, 2026, this Claude model correctly distinguished all three calibration examples. Broader accuracy still depends on the functions and the reviewer. A finding is a prompt to inspect the code.

To find outstanding required work, capture `linting/required.py` to a log and search for a module path or rule. The structural rules now include the full package. The module-size and function-alias rules also apply to the plant. Use the current checker output to see which modules still need work.

## where does each part live?

- **stage 1** - the two Ruff rules, Python file types and exclusions live in [ruff.toml](ruff/ruff.toml). Ruff also respects repository ignore files and inline suppressions. archives and generated run outputs are excluded.
- **stage 2** - edit the source directory, category registry and statement limit in [rules.toml](structure/rules.toml). the [checker](structure/check.py) implements the diagnostics.
- **stage 3** - the [excerpt tool](semantics/excerpt.py) extracts a function and supplies the three calibration variants. the [model runner](semantics/model_review.py) applies the [review prompt](semantics/reviewer_prompt.md).
- **shared** - [required.py](required.py) runs stages 1 and 2. [tests](tests/) covers the required runner, structural rules, runtime annotations, and semantic review examples.
