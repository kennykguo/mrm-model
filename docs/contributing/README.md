# Contributing

How to change the code and the documentation of this project.

| Task | Guide |
| --- | --- |
| Write or review a Python function | [Code style](CODE-STYLE.md) · [Automatic checks](../../linting/README.md) |
| Name a physical quantity | [Quantity names](QUANTITY-NAMES.md) |
| Write or edit a documentation page | [Writing documentation](#writing-documentation) |

## Writing documentation

Most readers are photonics engineers. Some are software or control engineers with no photonics background. None of them has seen this project before.

### Content

1. **Lead with the purpose.** Start with one or two sentences that say what the page is for. Then give the steps or the facts.
2. **Use plain words.** Write "the Lightmatter 2026 eight-ring transmitter" or "the default device", not an internal nickname. Spell out a descriptive name in place of a symbol or abbreviation.
3. **Say what it is, then give the code.** Write "how much modulation varies over temperature (`VAL-4c`)", never `VAL-4c` alone. Give a code only when the reader needs it to find something in the repository.
4. **Define each technical term where it first appears on a page**, in a few plain words. If it is used on several pages, add it to the [glossary](../GLOSSARY.md).
5. **Physics before equations, equations before code.**
6. **Give a number a comparison.** "5 pm, about 0.07 °C" means more than "5 pm".
7. **Leave out history.** Commit names, run identifiers and dates of old fixes belong in the [change log](../reference/CHANGELOG.md).
8. **Keep pages short.** Use short sentences and link to detail.

### Format

- One H1 title in each page. Headings are in sentence case and are statements, not questions: "Evidence labels", not "how strong is the evidence?".
- Use conventional section names where they fit: "Installation", "Quick start", "Usage", "How it works", "Reference".
- Put commands in fenced code blocks, and reference data in tables.
- Write commands, file paths, setting names and device names exactly as they are in the code.
- Use relative links, and match the case of the file name. Markdown files other than `README.md` and `AGENTS.md` have names in capitals, such as `docs/learn/3-HEAT.md`.
- Link only to files that are on GitHub. The `local/` and `archive/` folders are not.

## Where files go

Every tracked file must sit in one of these folders and be a kind that folder accepts. A required check, [`linting/repository_layout.py`](../../linting/repository_layout.py), rejects anything else. Its tables are the exact rules.

| Folder | Contents |
| --- | --- |
| `mrm/` | The Python package, its stored data and a README in each folder |
| `experiments/` | Experiment files (`.yaml`) and one README. No scripts and no subfolders |
| `examples/` | Code to copy: controller templates, example disturbances and the tutorial notebook |
| `viewer/` | The browser viewer and its demonstration data |
| `tests/` | Tests and their stored reference data |
| `tools/` | Scripts for maintainers: generators, benchmarks and reports |
| `linting/` | The required checks and their tests |
| `spice/` | The SPICE version of the model |
| `docs/` | Markdown pages, the pictures they show, and the few data files that tests and tools read |

Inside `docs/`:

| Folder | Contents |
| --- | --- |
| `docs/learn/` | Pages to read in order |
| `docs/how-to/` | One task for each page |
| `docs/results/` | What was found, and how far to trust it |
| `docs/reference/` | Material to look up. Some of it is generated. |
| `docs/research/` | Literature notes behind the values |
| `docs/pictures/` | Pictures used by these pages. Each one must be shown by a page |

Rules for files that are not code:

- **Names.** Markdown file names are capitals (`3-HEAT.md`). No spaces in any name.
- **Size.** No file over 5 MB unless the layout check lists it.
- **No working files.** Logs, scratch output, drafts and editable drawings stay out of git.
- **Not for the repository?** Put drafts and private notes in `local/`, and retired work in `archive/`. Git ignores both, so nothing there reaches GitHub.
- **A new kind of file** needs a new line in the layout check's tables, in the same commit.

## Generated pages

Don't edit these by hand.

| Page | Command that writes it |
| --- | --- |
| `docs/reference/PARAMETER-VALUES.md` | `.venv/bin/mrm params table lightmatter_2026_eight_ring_transmitter --out docs/reference/PARAMETER-VALUES.md` |
| `docs/reference/PARAMETER-KEYS.md` | `.venv/bin/mrm params keys` |
| `docs/reference/VARIABLES.md` and `docs/reference/variables/*.json` | `.venv/bin/python tools/gen_variable_map.py` |
| `docs/results/CONTROLLER-SCORECARD.md` | `tests/validation/test_controllers_on_engine.py` |
