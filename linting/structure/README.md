# Function structure check

A required check that every function states its purpose, its physical quantities and the reason for each decision, inside the function itself. It inspects Python syntax and comment placement. Whether the comments mean the right thing is the job of the advisory [isolated-function review](../semantics/README.md). [All checks](../README.md)

## Usage

From the repository root, check everything or one file.

```sh
.venv/bin/python -m linting.structure.check
.venv/bin/python -m linting.structure.check mrm/plant/thermal.py
```

A finding gives the file, line, rule and reason. The exit code is 0 for a clean run, 1 for findings and 2 for invalid input.

## What is checked

The default scope is every function definition in every Python file under `mrm/`: public and private functions, methods, properties, static and class methods, async functions and Numba kernels. Decorators and visibility give no exemptions. A nested definition is a violation on the enclosing function.

- The source directory is set in [rules.toml](rules.toml). New modules, including package initializers, are picked up automatically by the checker and its regression tests.
- Paths given on the command line replace the default scope for that run. Each must be an existing Python file.
- The checker reads source without importing it.
- A separate [runtime annotation test](../tests/test_type_contracts.py) resolves every input and result annotation against the module's real namespace. This catches names that parse but fail at runtime.

## Naming a function

Name a function `category_subject`, or `_category_subject` for a private one. The first word must be a category from the registry. The subject starts with a lowercase letter and uses lowercase letters or digits separated by single underscores. Use a verb in the subject when it clarifies the operation. Above the function, write a purpose comment that says what it achieves.

| Prefix | Choose it when the caller wants | Example |
| --- | --- | --- |
| `physics_` | A physical quantity, response, bound or time update | `physics_linear_hold_lag_weights` |
| `solver_` | Unknown fields or states that satisfy a set of equations | `solver_exact_ring_fields_and_energy` |
| `cache_` | A saved calculation checked, reused or invalidated | `cache_matches_last_optical_evaluation` |
| `packing_` | A flat buffer built or viewed as structured arrays | `packing_view_self_heating_optical_inputs` |
| `validation_` | Confirmation that data or a calculation satisfies a condition | `validation_thermal_step_array_shapes` |
| `assembly_` | A constructed model, layout, workspace or heat path | `assembly_thermal_system` |
| `io_` | A model artifact located, read, written or verified | `io_load_rom` |
| `helper_` | An index, selection, normalized array or other supporting operation | `helper_shared_or_world_row_index` |

Choose the prefix from the result the caller needs. A Numba kernel with `cache=True` can still be a field solver. A function that hands back views into packed memory belongs to packing even if the views contain physical quantities.

The registry also reserves subject verbs for one category. For example, `helper_solve_ring_fields` fails because `solve` belongs to the solver category. To add a category, add its meaning and reserved verbs to the registry and a real example to the table above.

### Names fixed by an interface

Some names are called by Python or by the controller interface and must stay as they are. Their purpose, contracts and body are still checked.

- Python protocol methods, such as `__init__`, `__post_init__`, `__iter__` and `__enter__`.
- The public controller interface: `reset`, `step`, `telemetry`, the `from_params` class factory and the `load_factory_cal` hook. The checker follows controller base classes through package imports and recognizes the composite controller, bridge and vector recorder that implement the same protocol. [Python controller template](../../examples/controllers/template_python_controller.py)
- The runner's three lifecycle methods on the truth-fed validation controller.
- The run writer's `to_dict` method on a Sobol sensitivity result.
- The three methods the bridge calls on a custom byte transport to send, receive and close a stream.
- The `leaves` property on the controller's restricted device view, shared with a device configuration.

An unrelated class with a method called `step` still needs a name that describes the calculation.

### One name per function

The checker reports `function-alias` when a function gets a second spelling. It follows module and class assignments, renamed imports of package functions, and same-name re-exports. An ordinary import or re-export under the original name is fine. When you rename a function, update imports, callers, entry points and examples together.

A second function that only passes its positional inputs to the first, in the same order, is also an alias when both have the same decorators and neither changes the defaults. The same applies to a method that forwards every argument to another method on the same instance or class. Calling a method on a different object is a distinct operation.

## Rules

| Rule | Condition that triggers it |
| --- | --- |
| `syntax` | Python cannot parse the file. |
| `name` and `category` | The definition breaks the prefix or spelling rule, or its first subject word is reserved for another category. |
| `purpose` and `summary` | The comment block directly above the first decorator or definition lacks a purpose comment, or the function uses a docstring. |
| `signature` and `type` | A parameter or return annotation is absent, several parameters share a declaration line, or fixed tuple result types share a line. |
| `contract` and `local` | A parameter or result lacks a same-line `# name = symbol (units) - meaning - type storage` comment, or points to a definition above, below or elsewhere. Use `(1)` for dimensionless quantities. For `None`, give the effect or failure condition. Result comments can use a descriptive name, `return`, or the matching `return[index]` for a tuple item. |
| `storage`, `shape` and `axis` | A simple scalar or recognized precision-specific array annotation disagrees with its storage description, an array description lacks shape, length, capacity or broadcast information, or a symbolic axis in a shape, capacity or broadcast tuple lacks a local `# axes -` definition. |
| `nested` and `return` | A function contains another function, the file contains a lambda, or two values in a returned tuple start on the same line. |
| `path` and `branch` | A compound statement, alternative branch or early exit lacks an explanation at that path. A guard comment can explain its immediate return, raise, break or continue. Other exits need their own explanation. |
| `choice` | A statement selects between expressions with `x if condition else y` without a local comment. |
| `math` | A calculation group reaches arithmetic or a recognized numerical call before its first explanation. A blank line or completed compound statement starts a new group. The list of numerical calls is in [check.py](check.py). |
| `physics-math` | In a public or private physics function, each arithmetic assignment, update, return, expression or condition needs an explanation immediately above it or within the statement. Array-address arithmetic alone does not trigger this rule. |
| `math-symbol` and `greek-name` | A single-letter local introduced by assignment is not defined in the function's comments or contracts, or a Greek letter is not named in English, such as `gamma` for a wavelength half-width. If a comment uses a Greek glyph, also give its English name locally. |
| `chain-rule` | Multiplied derivative names expose a shared variable, such as `d_power_d_phase * d_phase_d_temp`, and the chain rule is not identified beside the product. The advisory review checks compositions written with other names and the physical meaning of each factor. |
| `block` | More than six consecutive statements in the same suite share one explanation. A new branch starts its own count. |
| `delegation` | A body that is a single return of a directly named function call lacks a comment explaining what the call supplies. |
| `module-size` | A module is longer than 800 physical lines, including comments and blank lines. Split around a responsibility a reader can name, such as recording traces, planning a sweep, or fitting a thermal response. Keep the explanatory comments with their calculations. |
| `function-alias` | A function has a second name. See [One name per function](#one-name-per-function). |

A qualifying comment starts with `# ` and contains at least three alphabetic words. Signature contracts, axis declarations, tooling directives, reader marks and bare category labels do not count. A header never satisfies an in-body check. The six-statement limit is a ceiling: explain a change of physical reasoning where it happens, even when two equations are adjacent.

## Writing comments

- State the mathematical relationship next to each physical calculation.
- Introduce each symbol with its physical meaning and units before or at first use. A local signature contract can supply those definitions.
- Write Greek names in English, including in compound symbols such as `lambda_r`.
- Say what is held fixed for a derivative. Name a rule where it is used and show the intermediate quantity that makes it apply.
- Use short single-line `#` comments in lowercase plain English, one complete thought per line. Keep the case required by units, symbols, code identifiers and proper names. Use a hyphen for a prose label. Keep Python punctuation and mathematical notation intact.
- Leave personal reader annotations to the reader.

For example, in the absorption model, `y` is signed wavelength detuning in half-widths and `gamma` is the wavelength half-width in metres. With fixed laser wavelength and width, `dy/dT = (dlambda_r/dT)/gamma`. Beside the accumulation write:

```python
# chain rule through detuning y - add (dP/dy)*(dy/dT) in watts per kelvin.
```

This check verifies the structure it can detect. The [isolated-function review](../semantics/README.md) evaluates the mathematics and its explanation. Controlled vocabulary, physical accuracy and sentence clarity are review criteria.
