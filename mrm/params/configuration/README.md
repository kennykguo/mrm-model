# configuration

The loader behind `io_load_device` in `mrm/params/config.py`. It reads a preset and its parents, resolves values that come from solver files, applies alternatives and overrides, and validates the result. The output is a `Config` whose values stay in the units named by their keys. Nothing here is physics; the only arithmetic is a table interpolation and a few checks.

The load order is inheritance, artefact resolution, alternative selection, overrides, then validation. Later stages win.

## where to find things

| file | what it does |
| --- | --- |
| [yaml_reader.py](yaml_reader.py) | Reads YAML with a loader that also accepts `1e6` and `1.0e6` as floats. |
| [inheritance.py](inheritance.py) | Finds a preset by name, reads its `extends` chain, and merges settings and parameter records parent first. |
| [leaves.py](leaves.py) | Builds one physical leaf: its value, provenance and alternatives, including a value read from an artefact and its fallback. |
| [artifacts.py](artifacts.py) | Reads a value from a saved solver file after checking its sidecar and sha256, with optional interpolation along one table axis. |
| [choices.py](choices.py) | Parses command-line overrides and the named choices of a hypothesis. |
| [pins.py](pins.py) | Selects a leaf alternative or pins an uncertainty entry, and keeps correlated hypotheses consistent with that selection. |
| [overrides.py](overrides.py) | Applies the experiment author's final values to leaves, entry fields and settings, and holds them across world draws. |
| [checks.py](checks.py) | Runs every check on the resolved device and collects all problems into one `ConfigError`. |
| [value_checks.py](value_checks.py) | Type, finiteness, bounds and table-record checks of each field, and the whole-tick check of periods and rates. |
| [numeric_checks.py](numeric_checks.py) | Checks that an interval, normal or lognormal uncertainty can be drawn and stays inside the leaf's declared range. |
| [uncertainty_checks.py](uncertainty_checks.py) | Checks the target and law of each world-level uncertainty entry. |
| [hypothesis_checks.py](hypothesis_checks.py) | Checks named alternatives and that the nominal choice matches the nominal device. |
| [variation_checks.py](variation_checks.py) | Checks per-leaf variation spreads and the correlated geometry variation block. |
| [entry_evidence.py](entry_evidence.py) | Checks the allowed fields and the provenance, generation and source of an uncertainty or variation entry. |
| [entries.py](entries.py) | The records `Leaf`, `UncertaintyEntry` and `VariationEntry`. |
| [records.py](records.py) | `Config`: lookup of values (preset units or SI), ring and line counts, the resolved tree, and its sha256 fingerprint. |
| [serialization.py](serialization.py) | Puts leaves and entries back under their YAML headings for the record saved with a run. |
| [definitions.py](definitions.py) | Allowed entry fields, the provenance ranking, and the error types `ConfigError`, `ArtefactError`, `MissingArtefactError`. |

## artifacts.py

| function | what it computes |
| --- | --- |
| `_helper_interpolate_solver_table` | linear interpolation of a one-axis table at the requested coordinate. The axis must be strictly monotonic (a descending axis is reversed first), and a coordinate outside the table range is an error, so there is no extrapolation. |

## value_checks.py

| function | what it computes |
| --- | --- |
| `_validation_period_in_ticks` | converts a period $`T`$ (or $`1/\mathrm{rate}`$) to ticks $`n = T / \Delta t`$ with $`\Delta t`$ the plant tick in s, and reports an error when $`\lvert n - \mathrm{round}(n) \rvert > 10^{-6} \max(1, \lvert n \rvert)`$ |

## definitions.py

| function | what it computes |
| --- | --- |
| `helper_evidence_rank` | position of a provenance label in `PROVENANCE_RANK` (0 is strongest: printed, private, read-off, calibrated, inferred, solver, literature, assumed, override). A qualifier in brackets can only weaken it, so `solver(assumed-geometry)` ranks as assumed. |
| `helper_weakest_evidence` | the label with the largest rank among a calculation's inputs; assumed when there are none |
