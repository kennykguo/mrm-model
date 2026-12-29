# Contributing

Thank you for helping. The full guide is in [docs/contributing](docs/contributing/README.md).

## Before you open a pull request

```sh
.venv/bin/python linting/required.py
.venv/bin/python -m pytest tests/verification/test_optics.py -q
```

The first command runs every required check: Python errors, function documentation, folder READMEs, experiment descriptions and the repository layout. The second is an example: run the test files that cover what you changed. The full suite takes over an hour; [the tests guide](tests/README.md) shows how to find the right tests.

## Ground rules

- **One concern in each commit**, with a short message that says what changed.
- **Every file has a place.** [Where files go](docs/contributing/README.md#where-files-go) lists what each folder holds. The layout check rejects anything else.
- **Plain words in documentation.** Spell out a descriptive name in place of an internal nickname or abbreviation.
- **Say where a number came from.** Measured, fitted, calculated or assumed: [Trace a number](docs/how-to/TRACE-A-NUMBER.md).
