# experiments

Turns an experiment file into a list of runs, runs them, then summarizes the results and judges them against the acceptance criteria. [../experiment.py](../experiment.py) and [../cli.py](../cli.py) are the entry points; each case ends in one call to the runner or to the locked steady-state survey. Most of this folder is planning and bookkeeping; the few formulas are listed below.

## Files

| File | What it does |
| --- | --- |
| [settings.py](settings.py) | Experiment kinds, extension options, old-name aliases and their input checks. |
| [source_files.py](source_files.py) | Captures the YAML files an experiment reads, with their bytes, for the run directory and for reruns. |
| [configuration.py](configuration.py) | `Experiment`: resolved config, options, seeds, sweep grid and the experiment fingerprint (SHA-256 of the sorted JSON of its inputs). |
| [overrides.py](overrides.py) | Routes `path=value` overrides to the device config or the experiment options. |
| [options.py](options.py) | Validates run options and the self-reference times. |
| [corners.py](corners.py) | Resolves named corners to device alternatives and freezes the corner files. |
| [cases.py](cases.py) | `Case`, `CaseResult` and `ExperimentResult` records. |
| [case_plan.py](case_plan.py) | Builds the ordered case list: main case, sweep points, corners, sampled worlds. |
| [case_inputs.py](case_inputs.py) | Device, controller and start state of one case. |
| [preflight.py](preflight.py) | Checks clock, controller and scenario of every case before the first run. |
| [recording.py](recording.py) | Chooses the trace channels and window lengths. |
| [reference.py](reference.py) | Static pre-run that measures each ring's own operating point, and monitor deviations against it. |
| [case_run.py](case_run.py) | Runs one case and keeps scores, trace, final truth and manifest inputs. |
| [compression.py](compression.py) | Runs a real-time reference and the requested time compression and compares them world by world. |
| [certificates.py](certificates.py) | Fingerprint of the plant setup a compression certificate covers; reads a saved certificate. |
| [protocols.py](protocols.py) | The `run`, `sweep` and `mc` (Monte Carlo over sampled worlds) kinds. |
| [comparison.py](comparison.py) | The `compare`, `robust` and `acceptance` kinds: nominal, corners and sampled worlds per controller. |
| [survey.py](survey.py) | The locked steady-state survey as an experiment, with its summary numbers. |
| [population.py](population.py) | Reduces ring metrics to one value per world, then quantiles over worlds and rank stability between controllers. |
| [scoring.py](scoring.py) | Acceptance criteria: ring reduction, comparison, case selection, worst value. |
| [reporting.py](reporting.py) | Number formatting and the text tables of the report. |

## case_plan.py

| Function | What it computes |
| --- | --- |
| `helper_case_duration` | without an explicit duration, $`n = \mathrm{round}(T_\mathrm{scenario} / (c \, \Delta t))`$ ticks and duration $`n \, \Delta t`$, with time compression $`c`$ |
| `_assembly_sample_batches` | worlds are split into batches of at most `max_worlds_per_plant`; batch seeds are the base seeds plus the index of the batch's first world |

## recording.py

| Function | What it computes |
| --- | --- |
| `helper_record_window_ticks` | smallest whole number of controller periods per window that keeps at most $`M`$ samples: $`D = p \, \lceil n_\mathrm{ticks} / (p M) \rceil`$ with period $`p`$ ticks and $`M = 10000`$ by default |

## reference.py

| Function | What it computes |
| --- | --- |
| `helper_monitor_window_ticks` | window $`= \gcd(n_\mathrm{ticks}, n_\mathrm{score})`$ when that is at least $`\lceil n_\mathrm{ticks} / 10000 \rceil`$; otherwise the smallest divisor of $`n_\mathrm{score}`$ at or above that minimum |
| `assembly_operating_reference` | window width $`p \cdot \max(1, \mathrm{round}(T_w / (10 \, p \, \Delta t)))`$ ticks; the reference detuning (pm) and monitor current (A) are the median over the window means that start inside the last $`T_w`$ seconds |
| `packing_monitor_deviations` | $`100 \, (I_\mathrm{min} - I_\mathrm{ref}) / I_\mathrm{ref}`$ and $`100 \, (I_\mathrm{max} - I_\mathrm{ref}) / I_\mathrm{ref}`$ (percent), and $`\max(\lvert I_\mathrm{max} - I_\mathrm{ref} \rvert, \lvert I_\mathrm{min} - I_\mathrm{ref} \rvert) \cdot 10^6`$ (microampere) |

## compression.py

`_validation_world_speeds` checks every world on its own. The compression factor accepted for the batch is the smallest of the largest factors accepted per world; a world with no accepted factor counts as 1.

## population.py

| Function | What it computes |
| --- | --- |
| `packing_world_scores` | per world over its rings: worst and mean optical modulation amplitude (OMA) penalty (dB, NaN ignored), mean of the per-ring relative OMA (relOMA) in dB, sums of event counts and unlocked time, maxima of excursion length, lock error, mean bit error rate (BER), rail time and code range, count of rings unlocked or on a wrong line at the end; time to lock is the slowest ring, infinite if any ring ends unlocked |
| `packing_world_quantiles` | p5, p25, p50, p75, p95 over worlds with the inverted-CDF rule (no interpolation, so an infinite value stays infinite), min, max, mean, and the mean over finite values |
| `validation_rank_stability` | per world, Kendall tau-b between the controller ranks in that world and the nominal ranks (lower is better, NaN ranks worst, ties kept); reports mean, median and minimum tau over worlds where it is defined, and the fraction of worlds with exactly the nominal order |

## comparison.py

| Function | What it computes |
| --- | --- |
| `helper_worst_device_corner` | the corner with the largest tuple (rings on a wrong line, rings unlocked, worst OMA penalty, excursion count), compared in that order |
| `packing_worst_corner_scores` | per metric, the corner with the largest value; for the two relOMA metrics, the smallest |

## scoring.py

| Function | What it computes |
| --- | --- |
| `helper_reduce_rings` | selects the criterion's rings, then reduces over them with max, min, sum, mean, all, any, or keeps them |
| `validation_compare_values` | value `op` reference for `<=`, `<`, `>=`, `>`, `==`, `!=`; a NaN on either side fails every operator |
| `validation_experiment_criteria` | a criterion passes only if every world of every selected case passes and at least one case is selected; `band` passes when $`lo \le x_\mathrm{min} \le x_\mathrm{max} \le hi`$ using the metric's `_min` and `_max` values reduced over rings with min and max; `band_either_sign` also accepts the mirrored band $`[-hi, -lo]`$ |

## survey.py

`assembly_operating_point_survey` calls `solver_locked_steady_state` ([../steady_state.py](../steady_state.py)) and counts grid points without a code, with order-hop risk, and with a supply limit. It also reports the largest relOMA span over ambient across the bias points, in dB. This is the number checked by the bound that the oracle relOMA varies by less than 1 dB over temperature (BND-4).

## certificates.py

`helper_plant_fingerprint` is the SHA-256 of the sorted JSON of the device tree (without the experiment section and without `scenario.time_compression`), the start state and the world definitions.
