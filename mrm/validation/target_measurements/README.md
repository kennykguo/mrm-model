# target_measurements

Defines what a target is and how a prediction is judged against it. `targets_io.py` in the parent folder loads the target files with these pieces and re-exports the scorer. Look here for the exact pass rule of each tolerance kind.

## Files

| File | What it does |
| --- | --- |
| [types.py](types.py) | the `Target`, excluded-entry and `Evaluation` records, and whether a target is scored or fitted |
| [units.py](units.py) | parses the unit strings of the target files and converts values to SI |
| [entry_checks.py](entry_checks.py) | schema checks for one entry: value shape per kind, tolerance keys and ordering, and the unit suffix of the quantity name |
| [isolation.py](isolation.py) | static scan of the calibration code for imports or calls that could read the held-out target files |
| [scoring.py](scoring.py) | compares one prediction with one target under its fixed tolerance and returns pass, soft fail, fail or not scored |

`types.py`, `entry_checks.py` and `isolation.py` hold no math.

## units.py

| Function | What it computes |
| --- | --- |
| `_physics_factor_scale` | SI scale of one unit factor; an `rt_` prefix takes the square root of the token's scale, and a trailing 2 or 3 is a power (`um2` is $`10^{-12}`$) |
| `physics_unit_factor` | scale of a linear unit, $`x_\mathrm{SI} = k\,x`$, with $`k`$ the product of the numerator scales divided by the scales after `per` |
| `physics_to_si` | linear units as above; `c`: $`T_\mathrm{K} = T_\mathrm{C} + 273.15`$; `db`: natural-log power ratio $`x \ln(10)/10`$; `dbm`: $`P_\mathrm{W} = 10^{-3} \cdot 10^{P_\mathrm{dBm}/10}`$ |

## scoring.py

A comparison is made in the target's printed unit. $`p`$ is the prediction, $`v`$ the target value and $`\sigma`$ its standard deviation.

| Function | What it computes |
| --- | --- |
| `physics_rectified_sine` | published aggressor temperature waveform (a rectified sine) $`T(t) = T_\mathrm{max} - \Delta T\,\lvert \sin(\pi (t - t_0)/P) \rvert`$ in degC, with period $`P`$ (s) and a cusp at $`t_0`$ |
| `_helper_z_score` | $`z = \lvert r \rvert / \sigma`$ for one positive $`\sigma`$ |
| `_helper_max_z_score` | $`z = \max_i \lvert r_i \rvert / \sigma_i`$ with $`\sigma`$ a scalar, a list or a mapping aligned with the residuals |
| `_helper_band_excess` | miss of a predicted $`[p_0, p_1]`$ outside $`[\mathrm{lo}, \mathrm{hi}]`$: $`\max(\mathrm{lo} - p_0,\; p_1 - \mathrm{hi},\; 0)`$ |
| `validation_score_prediction` | the pass rule and the size of the miss for each tolerance kind (table below) |

`validation_score_prediction` by `tolerance.kind`. The miss is stored as `max_abs_residual`.

| Kind | Pass when | Miss |
| --- | --- | --- |
| `abs` | every $`\lvert p_i - v_i \rvert \le \mathrm{tol}`$ | $`\max_i \lvert p_i - v_i \rvert`$ |
| `rel` | every $`\lvert p_i - v_i \rvert \le \mathrm{tol} \cdot \lvert v_i \rvert`$ | $`\max_i \lvert p_i - v_i \rvert`$ |
| `interval` | every $`\mathrm{lo} \le p_i \le \mathrm{hi}`$ | $`\max\!\left(\max_i \max(\mathrm{lo} - p_i,\; p_i - \mathrm{hi}),\; 0\right)`$ |
| `inequality` | the worst element $`w`$ (minimum for `>=`, maximum for `<=`) satisfies the bound $`b`$ | $`\max(b - w, 0)`$ for `>=`, $`\max(w - b, 0)`$ for `<=` |
| `band` | $`\mathrm{lo} - \mathrm{slack} \le p_\mathrm{min}`$ and $`p_\mathrm{max} \le \mathrm{hi} + \mathrm{slack}`$ | the band excess; with `either_sign` the mirrored band $`[-p_\mathrm{max}, -p_\mathrm{min}]`$ is used when it misses by less |
| `rms_abs` | $`\sqrt{\mathrm{mean}\!\left((p - v)^2\right)} \le \mathrm{tol}`$ | that rms; for a parametric target $`v`$ is the rectified sine at the prediction's own times |
| `contour_asymmetry` | every offset error within `abs`, and the required side wider at every level | largest offset error over both sides (K) |
| `none`, `pending` | not scored | none |

Other rules in the same function:

- A prediction with a NaN or infinite value is a fail.
- For `inequality` with a `hard_value`, a miss that still satisfies the hard bound is a `soft_fail`.
- The pass or fail decision uses the tolerance only. $`z`$ is reported next to it: the aligned $`\max_i \lvert r_i \rvert / \sigma_i`$ for `abs` and `rel`, the miss divided by a scalar $`\sigma`$ for the other kinds, and none for `inequality`.
- A target whose status is not active, or whose tolerance is `none` or `pending`, does not count toward the scored result.
