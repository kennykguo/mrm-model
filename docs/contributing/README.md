# Contributing

| Task | Guide |
| --- | --- |
| Write or review a Python function | [Code style](CODE-STYLE.md) · [Automatic checks](../../linting/README.md) |
| Name a physical quantity | [Quantity names](QUANTITY-NAMES.md) |
| Write or edit a page in `docs/` | The rules below |

## Writing documentation

Write for someone who knows basic optics and has never seen this project. They will forget names quickly, so don't make them hold any.

1. **Answer first.** Put the conclusion in the opening lines.
2. **Say what it is, then give the code.** Write "how much modulation varies over temperature (`VAL-4c`)", never `VAL-4c` alone.
3. **One new idea at a time.** Define a word where it first appears. If it is used on several pages, add it to the [glossary](../GLOSSARY.md).
4. **Physics before equations, equations before code.**
5. **Give a number a comparison.** "5 pm, about 0.07 °C" means more than "5 pm".
6. **Leave out history.** Commit names, run identifiers and dates of old fixes belong in the [change log](../reference/CHANGELOG.md).
7. **Keep pages short.** Link to detail.
8. **Link only to files that are on GitHub.** The `local/` and `archive/` folders are not.

## Where does a file go?

| Folder | Contents |
| --- | --- |
| `docs/learn/` | Pages to read in order |
| `docs/how-to/` | One task for each page |
| `docs/results/` | What was found, and how far to trust it |
| `docs/reference/` | Material to look up. Some of it is generated. |
| `docs/research/` | Literature notes behind the values |
| `docs/pictures/` | Pictures used by these pages |
| `local/` | Drafts, private notes, editable drawings and bulky generated files. **Ignored by git.** |

## Generated pages

Don't edit these by hand.

| Page | Command that writes it |
| --- | --- |
| `docs/reference/PARAMETER-VALUES.md` | `.venv/bin/mrm params table g26 --out docs/reference/PARAMETER-VALUES.md` |
| `docs/reference/PARAMETER-KEYS.md` | `.venv/bin/mrm params keys` |
| `docs/reference/VARIABLES.md` and `docs/reference/variables/*.json` | `.venv/bin/python tools/gen_variable_map.py` |
| `docs/results/CONTROLLER-SCORECARD.md` | `tests/validation/test_controllers_on_engine.py` |
