# reporting

Builds the validation report. `report.py` in the parent folder calls it to compute four cached parts (predictions, identifiability, sensitivity, ranking) and to render each Markdown section and chart from them. Look here to see how a number or chart in the report is computed.

## Files

Computed parts come first, then the section writers, then the shared helpers.

| File | What it does |
| --- | --- |
| [definitions.py](definitions.py) | paths, the list of parts, the candidate calibration parameters, the sensitivity metrics and the fixed caveat strings |
| [predictions.py](predictions.py) | runs every target's replica on the nominal presets and the named corners, and builds the calibration Jacobian for the identifiability part |
| [uncertainty.py](uncertainty.py) | runs sampled worlds through the lock experiment and computes the tornado responses and Sobol indices of the sensitivity part |
| [ranking.py](ranking.py) | runs the controller comparison experiment, or imports a saved run, and copies its rank stability summary |
| [target_table.py](target_table.py) | section 1: one row per target with the measured value, tolerance, prediction, corner band and result |
| [closure.py](closure.py) | section 2: model consistency conflicts with their evidence, model choice and the tests that pin them |
| [calibration.py](calibration.py) | section 3.1: the fit record, the audit that only calibration targets were fitted, and the profile likelihood charts |
| [interpretation.py](interpretation.py) | sections 3 to 7: identifiability, uncertainty propagation, controller rank stability, source generations, textbook disagreements and contamination warnings |
| [plots.py](plots.py) | SVG charts: target z values, Jacobian singular values, tornado bars and Sobol indices |
| [provenance.py](provenance.py) | git stamp, input and code hashes, timing, cache load and save, and the staleness check of each part |
| [formatting.py](formatting.py) | number and table-cell formatting, and flattening of nested predictions into aligned vectors |

`definitions.py`, `ranking.py`, `calibration.py`, `interpretation.py`, `plots.py`, `provenance.py` and `formatting.py` hold no math of their own. The Kendall tau-b rank stability shown in section 5 is computed by the compare experiment in `mrm/sim` and only copied here.

## predictions.py

| Function | What it computes |
| --- | --- |
| `_helper_residual_scales` | one scale $`\sigma_i`$ per flattened prediction element: the target sigma (per point, per key or scalar) when it is positive, otherwise $`(\mathrm{hi} - \mathrm{lo})/4`$ for an interval tolerance, $`\mathrm{tol}/2`$ for `abs`, $`\mathrm{tol} \cdot \max \lvert v \rvert / 2`$ for `rel`, and NaN for any other kind |
| `assembly_identifiability_study` | central-difference Jacobian of the scored calibration predictions with respect to each candidate parameter (below), then `sensitivity.validation_identifiability` (which parameters the targets can pin down) |

`assembly_identifiability_study`. Each parameter $`x_j`$ has a prior range $`[\mathrm{lo}_j, \mathrm{hi}_j]`$. It is moved to $`x_j^\pm = \mathrm{clip}(x_j \pm h_j,\ \mathrm{lo}_j,\ \mathrm{hi}_j)`$ with $`h_j = \epsilon\,(\mathrm{hi}_j - \mathrm{lo}_j)`$ and $`\epsilon`$ = `rel_step` (default 0.05), so the difference is one-sided at a range end. With $`y_i`$ the flattened predictions:

```math
J_{ij} = \frac{y_i(x_j^+) - y_i(x_j^-)}{x_j^+ - x_j^-} \cdot \frac{\tfrac12 (\mathrm{hi}_j - \mathrm{lo}_j)}{\sigma_i}
```

The units are residual sigmas per prior half-width. A parameter is moved on another preset only where that preset has the same value as the Lightmatter 2026 eight-ring transmitter (preset `lightmatter_2026_eight_ring_transmitter`). A parameter without a scalar leaf and prior range gets a NaN column and is left out of the SVD.

## uncertainty.py

| Function | What it computes |
| --- | --- |
| `_helper_apply_transform` | metric transform before the Sobol indices: identity, or $`\log_{10}(1 + x)`$ for count metrics |
| `assembly_sensitivity_study` | one-at-a-time tornado worlds, screening of the `top` entries by normalized swing, then Saltelli and Jansen indices on $`(\mathrm{top} + 2) \cdot n_\mathrm{base}`$ worlds and a binned first-order check on the $`2 n_\mathrm{base}`$ independent rows; the estimators are in `sensitivity.py` |

`assembly_sensitivity_study` also measures noise from `n_rep` replicates of the nominal world, which differ only in their noise seeds:

```math
\mathrm{noise\ share} = \frac{\mathrm{Var}(y_\mathrm{replicates})}{V}
```

with the sample variance (one degree of freedom removed) in the numerator and $`V`$ the output variance over the Sobol $`A`$ and $`B`$ rows that were kept. Base rows with a non-finite value are dropped, and fewer than eight finite rows leave the indices uncomputed.

## closure.py

| Function | What it computes |
| --- | --- |
| `_helper_crosstalk_model` | thermal crosstalk from heater 1 to ring 0 in the nominal world (below) |

With $`r_k`$ the residues (K/W) and $`\tau_k`$ the time constants (s) of the lags on one source to observer path, the DC gain of a path is $`G = \sum_k r_k`$. The function reports

```math
\begin{aligned}
\text{crosstalk share} &= \frac{G_\mathrm{cross}}{G_\mathrm{self}} = \frac{\sum_{k \in \text{heater 1} \to \text{ring 0}} r_k}{\sum_{k \in \text{heater 0} \to \text{ring 0}} r_k} \\
\bar\tau_\mathrm{cross} &= \frac{\sum_k r_k \tau_k}{\sum_k r_k}
\end{aligned}
```

The second line is the gain-weighted mean response time of the crosstalk path: the time integral of the remaining rise after a power step, divided by the final rise.

## target_table.py

| Function | What it computes |
| --- | --- |
| `_helper_corner_band` | band of a prediction over the nominal and corner presets: $`[\min, \max]`$ for a scalar, $`\max_i \max_\mathrm{corners} \lvert y_i - y_{i,\mathrm{nominal}} \rvert`$ for a vector, and the count of corners whose prediction passes the target's tolerance |
