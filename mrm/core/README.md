# core

Shared foundations for the rest of the model: integer tick time, repeatable random draws, and the named channels between plant and controller. Nothing here imports the plant, the simulation or a controller.

## where to find things

| file | what it does |
| --- | --- |
| [timing.py](timing.py) | Converts seconds and rates to whole plant ticks, schedules controller and ADC edges, and stores delayed samples in fixed-size queues. |
| [rng.py](rng.py) | Counter-based random numbers (Philox4x32-10) addressed by seed, stream, element, tick and slot, with uniform, normal, Poisson and binomial samplers. |
| [channels.py](channels.py) | Re-exports the channel names, hardware table and packet layout from `channel_layout`. |
| [channel_layout/](channel_layout/README.md) | Defines each sensor and actuator channel, its integer code range and scale, and the flat observation and action vectors. |
| [options.py](options.py) | Reads experiment settings from nested maps or dotted overrides and merges them into one option tree. |
| [device_inputs.py](device_inputs.py) | Picks the value lookup and the fingerprint method from whichever kind of device provider a caller passes in. |
| [files.py](files.py) | Returns the SHA-256 of a file. |
| [\_\_init\_\_.py](__init__.py) | Package comment that says which file to read first. |

## timing.py

Time is an integer tick count $`k`$ of duration $`dt`$ (normally 1 microsecond). Tick $`k`$ is the end of the interval $`[k-1, k)`$. An edge schedule has a period $`P`$ and a phase $`\phi`$, both in ticks.

| function | what it computes |
| --- | --- |
| `validation_duration_ticks` | $`n = \mathrm{round}(t/dt)`$, accepted only when $`\lvert t/dt - n \rvert \le 10^{-9} + 4\epsilon\,\lvert t/dt \rvert`$ ($`\epsilon`$ is float64 machine epsilon) and $`t/dt \le 2^{62}`$ |
| `validation_rate_period_ticks` | the period $`1/f`$ of a rate $`f`$ in Hz as whole ticks, at least one |
| `helper_elapsed_seconds` | $`t = k \cdot dt`$ |
| `helper_is_schedule_edge` | true when $`k \ge \phi`$ and $`(k - \phi) \bmod P = 0`$ |
| `helper_next_schedule_edge` | smallest edge at or after $`k`$: $`\phi`$ if $`k \le \phi`$, otherwise $`k + ((P - r) \bmod P)`$ with $`r = (k - \phi) \bmod P`$ |
| `helper_schedule_edge_index` | $`j = \lfloor (k - \phi)/P \rfloor`$, or $`-1`$ before the first edge |
| `helper_schedule_edge_delay` | jitter of edge $`j`$ in whole ticks: $`d = \lfloor u\,(J + 1) \rfloor`$ with $`u`$ a uniform draw addressed by the edge index and $`J`$ the largest allowed delay |
| `helper_delay_queue_capacity` | worst-case queue length for latency $`L`$, push period $`P_\mathrm{push}`$ and pop period $`P_\mathrm{pop}`$: $`C = \lfloor (L + P_\mathrm{pop} - 1)/P_\mathrm{push} \rfloor + 1`$ |

`helper_first_observable_response_tick` gives the first controller edge that can see the effect of a command issued at edge $`k`$. Here $`\mathrm{next}_X(\cdot)`$ is `helper_next_schedule_edge` on the ADC or controller schedule and the $`L`$ are latencies in ticks.

```math
\begin{aligned}
k_\mathrm{act} &= k + L_\mathrm{ctrl} + L_\mathrm{dac} \\
k_\mathrm{sample} &= \mathrm{next}_\mathrm{adc}\left(k_\mathrm{act} + 1\right) \\
k_\mathrm{obs} &= \mathrm{next}_\mathrm{ctrl}\left(k_\mathrm{sample} + L_\mathrm{adc}\right)
\end{aligned}
```

The queue functions (`assembly_delay_queues`, `io_enqueue_delayed_value`, `io_release_ready_value`, `io_release_ready_values`, `helper_oldest_queued_value`, `helper_delay_queue_count`, `io_clear_delay_queues`) are ring buffers. A push writes at slot $`(\mathrm{head} + \mathrm{count}) \bmod C`$ and an entry is released once its release tick is at or before the current tick. `validation_timing_table` converts a whole table of settings and reports every bad key at once.

## rng.py

A draw is a pure function of its address, so results do not depend on batch size, thread order or earlier draws. World $`b`$ of a batch with base seed $`s`$ uses seed $`s + b`$ (`assembly_world_seeds`).

| function | what it computes |
| --- | --- |
| `helper_stream_id` | a fixed id for a named stream, or for `adc_`, `dac_` and `scenario_` names the category byte combined with the low 24 bits of the CRC-32 of the suffix |
| `helper_philox_words` | ten rounds of `_helper_philox_round` on a 128-bit counter with a 64-bit key (below) |
| `helper_world_stream_key` | 64-bit key $`K = 2^{32} x_1 + x_0`$, where $`x`$ is Philox of the counter (stream low word, stream high word, 0, `0x5EED5EED`) under the seed as key |
| `helper_event_random_words` | Philox of the counter (tick low word, tick high word, element index, $`2^{12}\cdot\mathrm{slot} + \mathrm{inner}`$) under $`K`$. The slot is below $`2^{20}`$ and the inner retry counter below $`2^{12}`$ |
| `_helper_uniform_from_words` | uniform in $`(0, 1)`$ from two 32-bit words $`a, b`$: $`u = \left(\lfloor a/2^5 \rfloor \cdot 2^{26} + \lfloor b/2^6 \rfloor + \tfrac{1}{2}\right) 2^{-53}`$, clamped to $`1 - 2^{-53}`$ |
| `helper_uniform_pair`, `helper_uniform_draw` | two uniforms from the four words of one Philox call, or the first of them |
| `helper_normal_pair`, `helper_normal_draw` | Box-Muller: $`z_0 = \sqrt{-2\ln u_1}\cos(2\pi u_2)`$, $`z_1 = \sqrt{-2\ln u_1}\sin(2\pi u_2)`$ |
| `helper_poisson_count` | Poisson count with mean $`\lambda`$ (below) |
| `helper_binomial_count` | Binomial$`(n, p)`$ count. It returns 0 for $`n \le 0`$ or $`p \le 0`$, $`n`$ for $`p \ge 1`$, and $`n - \mathrm{Binomial}(n, 1 - p)`$ for $`p > 1/2`$ |
| `_helper_binomial_lower_probability` | the sampler for $`0 < p \le 1/2`$ (below) |

`assembly_uniform_draws`, `assembly_normal_draws`, `assembly_poisson_counts` and `assembly_binomial_counts` fill a (worlds, elements) array with one draw per entry, in parallel over worlds only.

One Philox round on 32-bit words $`(c_0, c_1, c_2, c_3)`$ with round key $`(k_0, k_1)`$, where hi and lo are the upper and lower 32 bits of a 64-bit product:

```math
\begin{aligned}
p_0 &= \mathtt{0xD2511F53}\cdot c_0, \qquad p_1 = \mathtt{0xCD9E8D57}\cdot c_2 \\
(c_0, c_1, c_2, c_3) &\leftarrow \left(\mathrm{hi}(p_1) \oplus c_1 \oplus k_0,\ \mathrm{lo}(p_1),\ \mathrm{hi}(p_0) \oplus c_3 \oplus k_1,\ \mathrm{lo}(p_0)\right)
\end{aligned}
```

Before every round except the first the key advances by $`k_0 \leftarrow k_0 + \mathtt{0x9E3779B9}`$ and $`k_1 \leftarrow k_1 + \mathtt{0xBB67AE85}`$, modulo $`2^{32}`$.

Poisson, for $`\lambda < 10`$, inverts the cumulative distribution with one uniform $`u`$: start from $`p_0 = e^{-\lambda}`$, use $`p_k = p_{k-1}\lambda/k`$, and return the first $`k`$ whose cumulative sum reaches $`u`$ (stopping at $`\lfloor 10\lambda + 100 \rfloor`$). For $`\lambda \ge 10`$ it uses the PTRS transformed rejection method of Hoermann (1993) with uniforms $`u', v`$ per attempt:

```math
\begin{aligned}
b &= 0.931 + 2.53\sqrt{\lambda}, \qquad a = -0.059 + 0.02483\,b, \qquad
\alpha^{-1} = 1.1239 + \frac{1.1328}{b - 3.4}, \qquad v_r = 0.9277 - \frac{3.6224}{b - 2} \\
U &= u' - \tfrac{1}{2}, \qquad u_s = \tfrac{1}{2} - \lvert U \rvert, \qquad
k = \left\lfloor \left(\frac{2a}{u_s} + b\right) U + \lambda + 0.43 \right\rfloor
\end{aligned}
```

It accepts $`k`$ at once if $`u_s \ge 0.07`$ and $`v \le v_r`$, rejects if $`k < 0`$ or ($`u_s < 0.013`$ and $`v > u_s`$), and otherwise accepts when

```math
\ln v + \ln \alpha^{-1} - \ln\left(\frac{a}{u_s^2} + b\right) \le -\lambda + k\ln\lambda - \ln\Gamma(k + 1)
```

A mean that is not positive gives 0 and a mean of $`2^{62}`$ or more gives $`2^{62}`$. After 4096 rejected attempts it returns $`\max(0, \lfloor \lambda + \sqrt{\lambda}\,z + \tfrac{1}{2} \rfloor)`$ with a standard normal $`z`$.

Binomial, for $`np < 10`$, uses BINV inversion with $`q = 1 - p`$ and $`s = p/q`$: start from $`r_0 = q^n`$, use $`r_x = r_{x-1}\left((n + 1)s/x - s\right)`$, and subtract each $`r_x`$ from $`u`$ until $`u \le r_x`$. For $`np \ge 10`$ it uses BTRS (Hoermann 1993):

```math
\begin{aligned}
\sigma &= \sqrt{npq}, \qquad b = 1.15 + 2.53\,\sigma, \qquad a = -0.0873 + 0.0248\,b + 0.01\,p, \qquad c = np + \tfrac{1}{2} \\
v_r &= 0.92 - \frac{4.2}{b}, \qquad \alpha = \left(2.83 + \frac{5.1}{b}\right)\sigma, \qquad m = \lfloor (n + 1)p \rfloor, \qquad
k = \left\lfloor \left(\frac{2a}{u_s} + b\right) U + c \right\rfloor
\end{aligned}
```

It rejects $`k`$ outside $`[0, n]`$, accepts at once if $`u_s \ge 0.07`$ and $`v \le v_r`$, and otherwise accepts when

```math
\ln\frac{v\,\alpha}{a/u_s^2 + b} \le \ln\Gamma(m + 1) + \ln\Gamma(n - m + 1) - \ln\Gamma(k + 1) - \ln\Gamma(n - k + 1) + (k - m)\ln\frac{p}{q}
```

After 4096 rejected attempts it returns $`\lfloor np + \sigma z + \tfrac{1}{2} \rfloor`$ clipped to $`[0, n]`$.
