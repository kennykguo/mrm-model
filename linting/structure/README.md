# stage 2 - function structure

can a reader find the purpose, physical quantities and explanation for each decision inside the function? this required stage inspects Python syntax and comment placement. stage 3 evaluates the meaning of those comments. [three-stage overview](../README.md)

## which functions are checked?

the default scope is every function definition in every Python file anywhere under `mrm/`. this includes public and private functions, methods, properties, static methods, class methods, async functions and Numba kernels. decorators and visibility give no exemptions. nested definitions are inspected and produce a violation on the enclosing function.

the source directory lives in [rules.toml](rules.toml). its Python modules, including the package initializer and future additions, enter the checker and its regression tests automatically. explicit paths on the command line replace the default list for that run. each path must name an existing Python file. the checker reads source without importing it.

The naming rule applies to `def` and `async def`. Implement Python protocols under the name Python calls, such as `__init__` or `__post_init__`. Their purpose, contracts and body still receive the same checks. Ordinary functions use the category names below.

the separate [runtime annotation test](../tests/test_type_contracts.py) resolves input and result annotations against the actual namespace of every module in the same scope. this catches names that parse successfully but fail at runtime.

## how should a function start?

use `category_subject` or `_category_subject` for a private implementation. the first word must exactly match a category in the registry. the subject starts with a lowercase letter. subsequent words use lowercase letters or digits separated by single underscores. use a verb in the subject when it clarifies the operation. the name carries the category. write a purpose comment that explains what the function achieves.

| prefix | choose it when the caller wants | example |
| --- | --- | --- |
| `physics_` | a physical quantity, response, bound or time update | `physics_linear_hold_lag_weights` |
| `solver_` | unknown fields or states satisfying a set of equations | `solver_exact_ring_fields_and_energy` |
| `cache_` | a saved calculation checked, reused or invalidated | `cache_matches_last_optical_evaluation` |
| `packing_` | a flat buffer built or viewed as structured arrays | `packing_view_self_heating_optical_inputs` |
| `validation_` | confirmation that data or a calculation satisfies a condition | `validation_thermal_step_array_shapes` |
| `assembly_` | a constructed model, layout, workspace or heat path | `assembly_thermal_system` |
| `io_` | a model artifact located, read, written or verified | `io_load_rom` |
| `helper_` | an index, selection, normalized array or other supporting operation | `helper_shared_or_world_row_index` |

choose the prefix from the result the caller needs. a Numba kernel with `cache=True` can still be a field solver. a function that hands back views into packed memory belongs to packing even if the views contain physical quantities. the registry also assigns exclusive subject verbs. for example, `helper_solve_ring_fields` fails because `solve` belongs to the solver category. to introduce a category, add its meaning and exclusive verbs to the registry and add a real example here.

## what causes a diagnostic?

| rule | condition checked |
| --- | --- |
| `syntax` | Python cannot parse the file. |
| `name` and `category` | the definition breaks the prefix or spelling rule, or its first subject word is reserved for another category. |
| `purpose` and `summary` | the contiguous comment block directly above the first decorator or definition lacks a purpose comment, or the function uses a docstring. |
| `signature` and `type` | a parameter or return annotation is absent, multiple parameters share a declaration line, or fixed tuple result types share a line. |
| `contract` and `local` | a parameter or result lacks a same-line `# name = symbol (units) - meaning - type storage` comment, or points to a definition above, below or elsewhere. use `(1)` for dimensionless quantities. for `None`, give the effect or failure condition. result comments can use a descriptive name, `return`, or the corresponding `return[index]` for a tuple item. |
| `storage`, `shape` and `axis` | a simple scalar or recognized precision-specific array annotation disagrees with its storage description, an array description lacks shape, length, capacity or broadcast information, or a symbolic axis in a shape, capacity or broadcast tuple lacks a local `# axes -` definition. |
| `nested` and `return` | a function contains another function, the file contains a lambda, or two values in a returned tuple start on the same line. |
| `path` and `branch` | a compound statement, alternative branch or early exit lacks an explanation at that path. a guard comment can explain its immediate return, raise, break or continue. other exits need their own explanation. |
| `choice` | a statement selects between expressions using `x if condition else y` without a local comment. |
| `math` | a calculation group reaches arithmetic or a recognized numerical call before its first explanation. a blank line or completed compound statement starts a new group. the numerical call list is in [check.py](check.py). |
| `physics-math` | in a public or private physics function, each arithmetic assignment, update, return, expression or condition needs an explanation immediately above it or within the statement. array-address arithmetic alone does not trigger this rule. |
| `math-symbol` and `greek-name` | define single-letter locals introduced by assignment in the function's comments, including its contracts. use the English name for a Greek letter, such as `gamma` for a wavelength half-width. if a comment uses a Greek glyph, also give its English name locally. |
| `chain-rule` | when multiplied derivative names expose a shared variable, such as `d_power_d_phase * d_phase_d_temp`, identify the chain rule beside the product. the semantic review checks compositions expressed with other names and verifies the physical meaning of each factor. |
| `block` | more than six consecutive statements in the same suite share one explanation. a new branch starts its own count. |
| `delegation` | a body consisting of a single return of a directly named function call lacks a comment explaining what the call supplies. |

a qualifying comment starts with `# ` and contains at least three alphabetic words. signature contracts, axis declarations, tooling directives, reader marks and bare category labels do not count. a header never satisfies an in-body check. the six-statement limit is a ceiling. explain a change of physical reasoning where it happens, even when two equations are adjacent.

## how should comments read?

for each physical calculation, state the mathematical relationship next to the expression. introduce each symbol with its physical meaning and units before or at first use. a local signature contract can supply those definitions. write Greek names in English, including in compound symbols such as `lambda_r`. explain what is held fixed for a derivative. name a rule where it is used and show the intermediate quantity that makes it apply.

for example, in the absorption model, `y` is signed wavelength detuning in half-widths and `gamma` is the wavelength half-width in metres. with fixed laser wavelength and width, `dy/dT = (dlambda_r/dT)/gamma`. beside the accumulation write `# chain rule through detuning y - add (dP/dy)*(dy/dT) in watts per kelvin.` The required checker verifies detectable structure. the [isolated-function review](../semantics/README.md) evaluates the mathematics and its explanation.

use short single-line `#` comments in lowercase plain English. keep the case required by units, symbols, code identifiers and proper names. give each line one complete thought. use a hyphen for a prose label. keep Python punctuation and mathematical notation intact. leave personal reader annotations to the reader. controlled vocabulary, physical accuracy and sentence clarity are review criteria.

## how do i run the checker?

from the repository root, run the default scope or pass the path to one Python file.

```sh
.venv/bin/python -m linting.structure.check
.venv/bin/python -m linting.structure.check mrm/plant/thermal.py
```

a finding gives the file, line, rule and reason. the exit code is 0 for a clean run, 1 for findings and 2 for invalid input.

## Which names belong to an interface?

Python calls methods such as `__iter__` and `__enter__` by name. The public controller interface does the same for `reset`, `step`, `telemetry`, the `from_params` class factory and the `load_factory_cal` hook. Keep those names when implementing the interface. The checker follows controller base classes through package imports and recognizes the composite controller, bridge and vector recorder that implement the same protocol. An unrelated class with a method called `step` still needs a name that describes the calculation. All input, result and explanation rules apply to the interface methods. The truth-fed validation controller also implements the runner’s three lifecycle methods. A Sobol sensitivity result provides the run writer’s `to_dict` method to store its index estimates and confidence intervals. A custom byte transport supplies the three methods the bridge calls to send, receive and close a stream. The controller’s restricted device view exposes the same `leaves` property as a device configuration for readers of parameter ranges. [Python controller template](../../examples/controllers/template_python_controller.py)

## How large should a module be?

The checker reports `module-size` after 800 physical lines, including comments and blank lines. Split around a responsibility a reader can name, such as recording traces, planning a sweep, or fitting a thermal response. Keep the explanatory comments with their calculations.

Give each function one name. The checker follows module and class assignments, renamed imports of package functions, and same-name re-exports. It reports `function-alias` when a second spelling is introduced. Update imports, callers, entry points and examples together. An ordinary import or re-export under the original name preserves that name. A second function that only passes its positional inputs to the first one in the same order is also an alias when both have the same decorators and neither changes the defaults.

The same rule applies to methods that forward every argument to another method on the same instance or class. Calling a method on a different object is a distinct operation.
