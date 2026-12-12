# compilation

Helpers used by [../compiler.py](../compiler.py) to turn a scenario's named disturbances into the flat tables the tick evaluator reads: which output column each signal occupies, the sample tables in tick units, and bounds on each waveform's range and curvature.

## where to find things

| file | what it does |
| --- | --- |
| [layout.py](layout.py) | Assigns each signal a column range in the output vector, fills the default vector, splits each component's addressed elements into contiguous runs, and checks absolute commands and per-world row counts. No math. |
| [tables.py](tables.py) | Converts times and waveform parameters from seconds to plant ticks and packs the sample tables. |
| [bounds.py](bounds.py) | Bounds each component's value range and second time derivative, used to decide clipping and how many ticks can share one straight line segment. |
| [\_\_init\_\_.py](__init__.py) | Package docstring only. |

## tables.py

$`\Delta t`$ is the plant tick `dt_s` (s).

| function | what it computes |
| --- | --- |
| `packing_profile_ticks` | $`k = t / \Delta t`$, kept fractional. It is replaced by the nearest integer $`n`$ only when $`n \ne 0`$ and $`\lvert k - n \rvert \le \varepsilon_\mathrm{tick} + 4 \, \varepsilon \, \lvert k \rvert`$, with $`\varepsilon_\mathrm{tick} = 10^{-9}`$ (`TICK_ATOL`) and $`\varepsilon`$ the float64 machine epsilon. |
| `packing_profile_parameters` | Converts only the duration slots of the five waveform parameters to ticks, see below. |

`packing_profile_parameters` by component kind:

- `trapezoid`, `wavelength_sweep`: rise, high and fall go to ticks. If their sum exceeds the period in ticks by $`e > 0`$, the fall becomes $`\max(0, \text{fall} - e)`$.
- `random_walk`: the knot interval goes to ticks, $`K = t_\mathrm{knot}/\Delta t`$. The second and third parameters are rescaled to one knot interval: $`\sigma \to \sigma \sqrt{K \Delta t}`$ and $`\mu \to \mu \, K \Delta t`$, so the step standard deviation grows with the square root of elapsed time and the drift grows linearly.
- `smooth_step`, `random_levels`, `sampled`: the first parameter goes to ticks.

`packing_component_table` packs the value rows (and, for `pwl`, the knot times in ticks in front of them) for one contiguous run; analytic kinds get no table.

## bounds.py

A component contributes $`\text{offset} + \text{amp} \cdot m(r(t))`$, where $`r`$ is the raw generator value and $`m`$ is the identity or the `bernoulli_td` map $`m(r) = 2r(1 - r)`$.

`helper_curvature_bound` returns an upper bound on $`\lvert d^2/dt^2 \rvert`$ of the contribution, with $`A`$ = `amp_max`, period $`P`$ and step duration $`D`$ in seconds. Raw bounds:

| kind | $`\lvert r' \rvert \le`$ | $`\lvert r'' \rvert \le`$ | $`\max \lvert 1 - 2r \rvert`$ |
| --- | --- | --- | --- |
| `rect_sine` | $`\pi / P`$ | $`(\pi / P)^2`$ | 1 |
| `sine` | $`2\pi / P`$ | $`(2\pi / P)^2`$ | 3 |
| `smooth_step` | $`\pi / (2D)`$ | $`\tfrac{1}{2} (\pi / D)^2`$ | 1 |

With the identity map the bound is $`A \, \max\lvert r'' \rvert`$. With `bernoulli_td`, from $`m'' = 2 r'' (1 - 2r) - 4 (r')^2`$:

```math
\lvert m'' \rvert \le A \left( 2 \, \max\lvert r'' \rvert \cdot \max\lvert 1 - 2r \rvert + 4 \, \max\lvert r' \rvert^2 \right)
```

Two special cases:

- `wavelength_sweep` (linear in wavelength, curved in frequency $`c/\lambda`$): $`A \cdot 2 c \, v^2 / \lambda_\mathrm{min}^3`$, with sweep speed $`v = \lvert \Delta\lambda \rvert / \min(\text{rise}, \text{fall})`$ over the nonzero edges and $`\lambda_\mathrm{min} = \min(\lambda_0, \lambda_0 + \Delta\lambda)`$.
- `trapezoid`, `pwl` and linear `sampled` under `bernoulli_td`: $`4 A \, s_\mathrm{max}^2`$, with $`s_\mathrm{max}`$ the steepest segment slope from `helper_component_ramp_rate` in [../compression.py](../compression.py).

Every other case is straight between its edges and returns 0.

`_helper_generator_range` gives the interval $`[lo, hi]`$ of the mapped raw value while the component is active:

| kind | raw range |
| --- | --- |
| `const` | $`[1, 1]`$ |
| `trapezoid`, `rect_sine`, `smooth_step` | $`[0, 1]`$ |
| `sine` | $`[-1, 1]`$ |
| `wavelength_sweep` | between 0 and $`\Delta f = -c \, \Delta\lambda / (\lambda_0 (\lambda_0 + \Delta\lambda))`$ |
| `pwl`, `sampled` | min and max of the table, ignoring NaN |
| `random_walk` | $`[0, 0]`$ if both noise and drift are zero, otherwise unbounded |
| `random_levels` | uniform: its two endpoints; normal: the mean if the standard deviation is zero, otherwise unbounded; choice: min and max of the list. Then clipped to the component's clip limits. |

Under `bernoulli_td` a finite range maps to $`[\min(m(lo), m(hi)),\ \tfrac12]`$ if it contains $`r = \tfrac12`$, otherwise to $`[\min(m(lo), m(hi)),\ \max(m(lo), m(hi))]`$; an unbounded range maps to $`(-\infty, \tfrac12]`$.

`helper_contribution_range` returns the min and max over all worlds of $`\{0,\ \text{offset}_b + \text{amp}_b \cdot lo,\ \text{offset}_b + \text{amp}_b \cdot hi\}`$. Zero is included because the component is inactive outside its window. A zero amp contributes only its offset, and an infinite raw bound stays infinite with the sign of amp times the bound. The result is a superset of the reachable values and is used only to decide clipping.
