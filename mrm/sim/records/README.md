# records

Writes and reads a run directory, records where its inputs and code came from, and compares two runs bit for bit. [../manifest.py](../manifest.py) re-exports the names here. There is no physics in this folder; the only formulas are hashes and one difference measure.

## where to find things

| file | what it does |
| --- | --- |
| [directories.py](directories.py) | Finds the runs root, creates `<UTC time>_<hash8>/` with an `inputs/` folder (adding `_2`, `_3` when the name is taken), converts values to strict JSON (non-finite numbers become strings), and publishes each file by writing a temporary file and renaming it. |
| [identity.py](identity.py) | Git commit, branch and a digest of uncommitted and untracked changes; library versions and CPU; the engine fingerprint. |
| [artifacts.py](artifacts.py) | Lists the measured, fitted and alternative data files a device config uses, with their SHA-256 and whether each one is selected. |
| [trace.py](trace.py) | Writes nested arrays to `trace.h5` and reads them back. Datasets keep their dtype and every bit. Slashes in names are stored as vertical bars. |
| [reader.py](reader.py) | Loads manifest, metrics, HDF5 data and resolved YAML from a run directory. |
| [comparison.py](comparison.py) | Compares the stored arrays of two runs and reports missing paths, differing paths and the largest difference. |

## identity.py

| function | what it computes |
| --- | --- |
| `io_engine_fingerprint` | SHA-256 over, for every engine source and data file in sorted order, its relative path, a zero byte, the file's SHA-256 and a newline; then the sorted JSON of the numerical environment (library versions, platform, numba CPU settings). Any byte edit changes it, comments included. |
| `io_git_identity` | commit and branch, plus a SHA-256 over the tracked diff and the contents of untracked files. `complete` is false when some input could not be read. |

## comparison.py

| function | what it computes |
| --- | --- |
| `validation_equal_bits` | two arrays are equal when shape and dtype match and their bytes are identical, so $`+0`$ and $`-0`$ differ and so do NaN values with different payloads |
| `helper_largest_change` | $`\max \lvert a - b \rvert`$ over elements where the difference is defined; integers are subtracted exactly, floats in at least double precision, complex values by magnitude |
| `validation_run_reproduction` | applies the two functions above to metrics, traces, final truth and kind-specific arrays, after mapping old experiment-kind names to current ones. JSON manifests and wall times are not compared. |
