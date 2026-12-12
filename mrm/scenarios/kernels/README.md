# kernels

Compiled (numba) routines that evaluate one disturbance waveform at one time, before its gain and offset are applied. The evaluation loop in [../evaluation.py](../evaluation.py) calls them for every component of every signal, and the plant stepper uses the edge finder to decide how far it may step with a straight-line hold.

## where to find things

| file | what it does |
| --- | --- |
| [clock.py](clock.py) | wraps a time into one period and finds the table interval that contains a time |
| [waveforms.py](waveforms.py) | raw value of each waveform kind at local time, including table lookups |
| [random_values.py](random_values.py) | random walk and held random levels, drawn from the counter random number generator and cached |
| [edges.py](edges.py) | time of the next point where a waveform, a component or a whole signal stops being a straight line |
| [\_\_init\_\_.py](__init__.py) | package docstring only |

## symbols

| symbol | meaning | unit |
| --- | --- | --- |
| $`x`$ | local waveform time, measured from the component start and including its phase | ticks |
| $`P`$ | period of a repeating waveform | ticks |
| $`x_P`$ | position inside the cycle, $`0 \le x_P < P`$ | ticks |
| $`r, h, f`$ | rise, high and fall durations of a trapezoid (`p0`, `p1`, `p2`) | ticks |
| $`D`$ | duration of a smooth step (`p0`) | ticks |
| $`d`$ | knot spacing, sample spacing or hold interval (`p0`) | ticks |
| $`t_i, v_i`$ | stored knot times and values of a table | ticks, raw units |
| $`z_j, u_j`$ | standard normal and uniform draw at counter $`j`$ for one element and stream slot | 1 |
| $`h_s`$ | longest step allowed on a curved waveform (`CF_HSMOOTH`) | ticks |

The raw value is dimensionless for the shaped kinds and in table or draw units for the others. The caller turns it into a signal contribution as `offset + amp * raw`.

## clock.py

| function | what it computes |
| --- | --- |
| `helper_cycle_position` | $`x_P = \mathrm{fmod}(x, P)`$, and when that is negative $`x_P = \min(\mathrm{fmod}(x, P) + P,\ P^-)`$ where $`P^-`$ is the largest float below $`P`$ |
| `helper_knot_interval` | binary search for the index $`i`$ with $`t_i \le x < t_{i+1}`$; returns $`-1`$ for $`x < t_0`$ and $`n-1`$ for $`x \ge t_{n-1}`$; at a repeated time the later knot wins |

## waveforms.py

`helper_raw_waveform_value` selects one of the shapes below by `kind`. Constant returns 1 and an unknown kind returns 0.

`helper_trapezoid_level`, the fraction of full amplitude in one cycle:

```math
g(x) = \begin{cases}
x_P / r & x_P < r \\
1 & r \le x_P < r + h \\
1 - (x_P - r - h)/f & r + h \le x_P < r + h + f \\
0 & \text{otherwise}
\end{cases}
```

Zero rise and fall give a square wave. Zero high time gives a triangle or a sawtooth.

| kind | raw value |
| --- | --- |
| const | $`1`$ |
| trapezoid | $`g(x)`$ |
| wavelength sweep | $`\Delta f = -c\,\Delta\lambda / (\lambda_0 (\lambda_0 + \Delta\lambda))`$ with $`\Delta\lambda = g(x)\,p_4`$, $`\lambda_0 = p_3`$ (m) and $`c`$ the speed of light, so the scan is linear in wavelength and the result is in Hz (`physics_frequency_shift_hz` in [../wavelength.py](../wavelength.py)) |
| rectified sine | $`\lvert \sin(\pi x_P / P) \rvert`$ |
| sine | $`\sin(2\pi x_P / P)`$ |
| smooth step | $`0`$ for $`x \le 0`$, $`\tfrac12 (1 - \cos(\pi x / D))`$ for $`0 < x < D`$, $`1`$ for $`x \ge D`$ |
| piecewise linear table | `helper_knot_table_value` |
| sampled table | `helper_sample_table_value` |
| random walk | `cache_random_walk_level` |
| random levels | `cache_interval_level` |

| function | what it computes |
| --- | --- |
| `helper_knot_table_value` | with $`i`$ from `helper_knot_interval` (on $`x_P`$ if the table repeats, else on $`x`$): $`v_0`$ before the first knot, $`v_{n-1}`$ at or after the last, $`v_i`$ exactly on a knot, otherwise $`v_i + \frac{x - t_i}{t_{i+1} - t_i}(v_{i+1} - v_i)`$ |
| `helper_sample_table_value` | with $`u = x/d`$, $`i = \lfloor u \rfloor`$, $`\phi = u - i`$: linear replay gives $`v_i + \phi\,(v_{i+1} - v_i)`$, hold replay gives $`v_i`$. A single pass returns $`v_0`$ for $`u \le 0`$ and $`v_{n-1}`$ for $`u \ge n-1`$. A repeating table wraps $`u`$ into $`[0, n)`$ and uses $`v_0`$ after $`v_{n-1}`$ |

Both tables can store one value row per addressed element.

## random_values.py

Draws come from `helper_normal_draw` and `helper_uniform_draw` in `mrm/core/rng.py`, addressed by (key, element, counter $`j`$, slot). The value depends only on that address, so the result does not depend on the order of evaluation. The cache only saves repeated draws.

`cache_random_walk_level`, a random walk at knots every $`d`$ ticks with linear interpolation between knots. $`\mu`$ is the mean and $`\sigma`$ the standard deviation of one increment (raw units), and the walk is 0 for $`x \le 0`$.

```math
\begin{aligned}
W_0 &= 0, \qquad W_{j+1} = W_j + \mu + \sigma z_j \\
W(x) &= W_j + \left(\tfrac{x}{d} - j\right)(W_{j+1} - W_j), \qquad j = \lfloor x/d \rfloor
\end{aligned}
```

The compiler ([../compilation/tables.py](../compilation/tables.py)) converts the authored rates to one knot: $`\sigma = \sigma_\mathrm{s}\sqrt{d\,\Delta t}`$ and $`\mu = \mu_\mathrm{s}\, d\,\Delta t`$, with $`\sigma_\mathrm{s}`$ per root second, $`\mu_\mathrm{s}`$ per second and $`\Delta t`$ the tick length in s.

`cache_interval_level`, one level held for each interval. The counter is $`j = \lfloor x/d \rfloor`$, or $`j = 0`$ for $`x \le 0`$ or an infinite $`d`$ (one draw for the whole run).

| distribution | level before clipping |
| --- | --- |
| normal | $`v = a + b\,z_j`$ (mean $`a`$, standard deviation $`b`$) |
| uniform | $`v = a + (b - a)\,u_j`$ |
| choice | $`v = c_i`$ with $`i = \min(\lfloor u_j n \rfloor,\ n - 1)`$ from $`n`$ listed levels $`c_i`$ |

The returned level is $`\min(\max(v, lo), hi)`$.

## edges.py

`helper_waveform_break_distance` returns the distance in local time to the next point where the raw waveform changes slope.

| kind | distance |
| --- | --- |
| const | $`\infty`$ |
| trapezoid, wavelength sweep | to the nearest of the corners $`r`$, $`r+h`$, $`r+h+f`$ that lies ahead of $`x_P`$, else $`P - x_P`$ |
| rectified sine | $`\min(h_s,\ P - x_P)`$ |
| sine | $`h_s`$ |
| smooth step | $`-x`$ for $`x < 0`$, $`\min(h_s,\ D - x)`$ for $`0 \le x < D`$, $`\infty`$ after |
| piecewise linear table | $`t_{i+1} - x`$; a repeating table uses $`\min(t_{i+1} - x_P,\ P - x_P)`$; $`\infty`$ after the last knot of a single pass |
| random walk, random levels, sampled table | $`(\lfloor x/d \rfloor + 1)\,d - x`$; for $`x < 0`$ on a single pass it is $`d - x`$ for random levels and $`-x`$ otherwise; $`\infty`$ for an infinite $`d`$ or past the last sample |

| function | what it computes |
| --- | --- |
| `helper_next_disturbance_break` | plant tick of the next break of one component. With $`s`$ the time compression for a slow component (else 1) and $`\tau = s\,t`$: returns $`t_0/s`$ before the window, $`\infty`$ after it, otherwise $`\min(t_1,\ \tau + \text{gate},\ \tau + \min(\text{distance}, h_s)) / s`$, where gate is the time to the next burst on or off edge |
| `helper_last_linear_tick` | last tick $`k_b`$ up to which the summed signal is linear at the sampled ticks: $`k_b = \max(\lceil t^\ast - \epsilon \rceil - 1,\ k + 1)`$, with $`t^\ast`$ the earliest break over the signal's components and $`\epsilon`$ the tick rounding tolerance plus $`4\,\epsilon_\mathrm{mach}\,t^\ast`$. Returns $`k + 1`$ when the signal can clip and `NO_BREAK` when no break lies ahead |
