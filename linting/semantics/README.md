# Isolated-function review

An advisory review that asks one question of a function: can a reader who knows Python and equations explain it without opening any other file? Use the same standard when you write a comment and when you review one. Findings are advisory. [All checks](../README.md)

## How the review works

1. Read only the function's opening comments, decorators, signature and body. At each non-obvious equation, choice or early exit, ask why the next step follows.
2. Point to the words in the function that answer that question. Accept an adequate explanation wherever it appears in the function. If you had to supply a missing premise yourself, note the line where the reader needs it.
3. Check the suspected gap against related model code. Outside evidence can establish the physics. Only words inside the function can explain it to the isolated reader.
4. Report the source line, the unanswered question, the missing or incorrect relationship, and the shortest accurate single-line `#` comment. When writing the code, put that comment next to the decision and reread the function.

For a physics function, review each formula beside its implementation. Identify the code value, mathematical symbol, meaning and units of each quantity. Spell Greek names in English. Check that a derivative states what stays fixed and that a chain rule names its intermediate variable. For example, watts per unit detuning times detuning per kelvin gives watts per kelvin. [Required placement and symbol checks](../structure/README.md)

## Example

In `solver_ring_temperature`, why can the solver return `t_other` when `g == 0`? The model solves `T = T_other + g * P_abs(T)`. For finite absorbed power, zero gain removes the optical temperature rise on this step. The absorption callback still supplies the power and its temperature derivative at the known temperature.

The three calibration cases present the entire solver. Only the comment before the guard changes.

| Case | Comment | Judgment |
| --- | --- | --- |
| A | `# handle the zero gain case.` | **Vague.** It names the condition and leaves the reason for returning unstated. |
| B | `# zero gain makes the optical temperature rise zero this step, so t_other already solves the equation.` | **Clear.** It explains how the condition makes the returned temperature valid. Accept it. |
| C | `# the ring absorbs no light.` | **Incorrect.** Absorbed power can be positive when the thermal gain is zero. |

## Usage

Run every command from the repository root.

### Print a function

```sh
.venv/bin/python -m linting.semantics.excerpt mrm/plant/selfheat.py solver_ring_temperature
```

Give a qualified name such as `Class.method` for a method. Use `--case A`, `--case B` or `--case C` in place of the file and function to print a calibration case.

### Review one function with a model

This needs an authenticated Codex command-line tool.

```sh
.venv/bin/python -m linting.semantics.model_review mrm/plant/selfheat.py solver_ring_temperature \
  --verify-with mrm/plant/heat/steps.py physics_separate_known_heat_and_source_gain_for_observer
```

- The first pass receives only the complete function and its local header.
- If it flags a gap, a fresh pass checks the candidate against up to two callers or callees in the same file. `--verify-with FILE FUNCTION` chooses more relevant evidence.
- Each pass runs in an empty directory with tools disabled. The runner attaches the cited source lines to its report and rejects responses that use tools.
- Confirmed findings include the proposed comment. Candidates with insufficient evidence appear under `unverified_lines`.
- A completed review exits 0, including when it has findings. An invocation or validation error exits 2.
- Edits are left to the author. [Reviewer prompt](REVIEWER_PROMPT.md)

### Review every function

```sh
.venv/bin/python -m linting.semantics.package_review
```

This reviews every definition under `mrm/`. Reports are stored under `runs/verification-reports-and-replays/semantics/<source path>/<qualified name>.json`. Pass one or more module paths to narrow the run, and set `--jobs` to the number of modules to review at once. A successful exit means every requested review completed.

### Calibrate the reviewer

```sh
.venv/bin/python -m linting.semantics.model_review --calibrate
```

The isolated pass receives the full solver and the guard line. The runner withholds the expected judgment, the case label and the other variants. It scores exact classifications, missed issues and needless rewrites. An unverified issue counts as missed. Classifying an incorrect explanation as vague loses the exact classification even if the reviewer proposed a correction. Use `--model NAME` to select another available model.

With the default model, `gpt-6-luna`, the recorded run classified all three cases correctly, missed 0 of 2 issues and proposed 0 rewrites of 1 adequate comment. Measuring broader accuracy needs independently labeled examples.
