# traffic

The data on each lane and what the link reports about it. This folder counts the bits and ones sent each tick (which sets the ones density the optics averages over), turns the transmitted optical modulation amplitude (OMA) into receiver bit errors, and models the bit-statistics sampler that counts monitor readings above a threshold.

## Files

| File | What it does |
| --- | --- |
| [constants.py](constants.py) | pattern modes, pseudo-random bit sequence (PRBS) polynomials, published receiver reference values, random-stream slots |
| [hardware.py](hardware.py) | `DatapathHw`: resolves bit rate, pattern mode, receiver sensitivity, link loss and counter timing for each world; broadcasting and stream-key helpers |
| [patterns.py](patterns.py) | builds one PRBS period, packs it into words with prefix counts, and counts ones in any window of it |
| [transmission.py](transmission.py) | per-tick kernel: bits sent, ones sent and the ones density seen by the optics |
| [receiver.py](receiver.py) | Gaussian receiver: Q factor, bit error probability, and the chance that a monitor code is above a threshold |
| [counts.py](counts.py) | accumulates expected errors, draws the error count at the end of each counting period, queues and releases it |
| [monitor.py](monitor.py) | bit-statistics sampler: how many bits of a window read above the threshold |
| [bank.py](bank.py) | `DatapathBank`: holds the state and wraps the kernels; releases the lane channels at a controller edge |

## Symbols

| Symbol | Meaning | Unit |
| --- | --- | --- |
| $`R_b`$, $`dt`$ | line rate, plant tick | bit/s, s |
| $`\rho`$ | ones density asked for by the scenario | 1 |
| $`n`$, $`n_1`$, $`n_0`$ | bits, ones and zeros in a tick or window | bits |
| $`\mathrm{OMA}_\mathrm{tx}`$, $`\mathrm{OMA}_\mathrm{rx}`$ | optical modulation amplitude at the transmitter output and at the receiver | W |
| $`\mathrm{OMA}_\mathrm{sens}`$ | receiver sensitivity at the reference bit error rate $`\mathrm{BER}_\mathrm{ref}`$ | W |
| $`t_\mathrm{link}`$ | linear power transmission from transmitter bus to receiver diode | 1 |
| $`Q`$, $`Q_\mathrm{ref}`$ | Gaussian decision margin, and its value at $`\mathrm{BER}_\mathrm{ref}`$ | 1 |
| $`\mu_1, \mu_0, \sigma_1, \sigma_0`$ | mean and RMS noise of the monitor code at data levels one and zero | codes |
| $`c_\mathrm{thr}`$ | sampler threshold | codes |

## hardware.py

`DatapathHw.assembly_datapath_hardware` converts the settings: bits per tick $`R_b\, dt`$, $`t_\mathrm{link} = 10^{-L_\mathrm{dB}/10}`$, $`\mathrm{OMA}_\mathrm{sens} = 1\ \mathrm{mW} \cdot 10^{S_\mathrm{dBm}/10}`$, and the sampler time constant $`\tau_s = 1 / (2\pi f_\mathrm{3dB})`$.

| Function | What it computes |
| --- | --- |
| `DatapathHw.physics_lane_error_probabilities` | array form of the receiver law below: $`\mathrm{BER} = \max\left( \tfrac{1}{2} \mathrm{erfc}(Q/\sqrt{2}),\ \mathrm{BER}_\mathrm{floor} \right)`$ with $`Q = Q_\mathrm{ref}\, \mathrm{OMA}_\mathrm{tx}\, t_\mathrm{link} / \mathrm{OMA}_\mathrm{sens}`$; 0.5 when the received amplitude is not positive |

## patterns.py

| Function | What it computes |
| --- | --- |
| `assembly_prbs_cycle` | one period of $`2^k - 1`$ bits of the sequence $`a_m = a_{m-t} \oplus a_{m-k}`$ (polynomial $`x^k + x^t + 1`$), started from $`k`$ ones |
| `helper_count_set_bits` | number of set bits of a 32-bit word, by parallel bit sums |
| `helper_count_prbs_prefix_ones` | ones among the first $`x`$ bits of the period, $`F(x)`$, from the word prefix counts plus one masked word |
| `helper_count_prbs_window_ones` | ones in $`n`$ consecutive bits from position $`s`$ of the periodic sequence (period $`p`$, $`N_1`$ ones per period): with $`q = \lfloor n / p \rfloor`$, $`r = n - q p`$, $`s' = s \bmod p`$, the count is $`q N_1 + F(s' + r) - F(s')`$, or $`q N_1 + N_1 - F(s') + F(s' + r - p)`$ when the window wraps |

## transmission.py

| Function | What it computes |
| --- | --- |
| `helper_bits_transmitted_this_tick` | bits sent in tick $`k`$: $`R_b\, dt`$ when that is a whole number, else $`\lfloor (k+1) R_b\, dt \rfloor - \lfloor k R_b\, dt \rfloor`$ |
| `physics_transmitted_ones_in_window` | ones among $`n`$ bits: 0 for $`\rho \le 0`$ and $`n`$ for $`\rho \ge 1`$; mode off, $`n_1 = \lfloor \rho n + 0.5 \rfloor`$; tabulated PRBS at $`\rho = 0.5`$, the exact window count; otherwise $`n_1 \sim \mathrm{Bin}(n, \rho)`$ |
| `physics_transmit_pattern_for_world`, `physics_transmit_patterns` | per lane: clip $`\rho`$ to [0, 1], count $`n`$ and $`n_1`$, and return the density for the optics, $`\rho_\mathrm{out} = n_1 / n`$ (or $`\rho`$ itself in mode off, with no bits, or with traffic off); the PRBS position advances by $`n`$ modulo the period |

## receiver.py

The receiver is Gaussian and limited by thermal noise, so $`Q`$ is proportional to the received amplitude.

| Function | What it computes |
| --- | --- |
| `physics_gaussian_margin_from_ber` | $`Q = \sqrt{2}\; \mathrm{erfc}^{-1}(2\, \mathrm{BER})`$ for $`0 < \mathrm{BER} < 0.5`$ |
| `physics_receiver_bit_error_probability` | $`Q = Q_\mathrm{ref}\, \mathrm{OMA}_\mathrm{rx} / \mathrm{OMA}_\mathrm{sens}`$, $`\mathrm{BER} = \max\left( \tfrac{1}{2} \mathrm{erfc}(Q / \sqrt{2}),\ \mathrm{BER}_\mathrm{floor} \right)`$; 0.5 when the amplitude or the sensitivity is not positive |
| `physics_monitor_threshold_probability` | chance that a rounded code is above the threshold, $`p = \tfrac{1}{2} \mathrm{erfc}\left( \dfrac{c_\mathrm{thr} + 0.5 - \mu}{\sigma \sqrt{2}} \right)`$; with $`\sigma = 0`$ it is 1 if $`\mu \ge c_\mathrm{thr} + 0.5`$, else 0 |

## counts.py

The error counter keeps a running expected number of errors $`\Lambda`$ per lane and draws the reported count when a counting period closes.

| Function | What it computes |
| --- | --- |
| `physics_accumulate_lane_errors_for_world`, `physics_accumulate_lane_errors` | each tick, $`\Lambda \leftarrow \Lambda + \mathrm{BER}(\mathrm{OMA}_\mathrm{tx}\, t_\mathrm{link}) \cdot n`$, then closes the period if due |
| `physics_accumulate_errors_from_ber_for_world` | the same with the lane BER already computed by the caller, $`\Lambda \leftarrow \Lambda + \mathrm{BER} \cdot n`$ |
| `io_queue_completed_error_count` | when $`(k + 1) \bmod \mathrm{period} = 0`$: count $`\sim \mathrm{Poisson}(\Lambda)`$, reset $`\Lambda = 0`$, queue the count for tick $`k + 1 + \mathrm{latency}`$ |

`io_release_error_counts_for_world` and `io_release_error_counts` only move due counts out of the queue.

## monitor.py

`physics_monitor_bit_window_for_world` (batched by `physics_monitor_bit_windows`) models the sampler over the last $`n_\mathrm{win}`$ bits at a controller edge. The window holds $`n_1`$ ones (from `physics_transmitted_ones_in_window`, with the PRBS window ending at the lane's current bit position) and $`n_0 = n_\mathrm{win} - n_1`$ zeros. Each bit reads above the threshold with the probability of its level:

```math
\begin{aligned}
p_1 &= \tfrac{1}{2} \mathrm{erfc}\left( \frac{c_\mathrm{thr} + 0.5 - \mu_1}{\sigma_1 \sqrt{2}} \right), \qquad p_0 = \tfrac{1}{2} \mathrm{erfc}\left( \frac{c_\mathrm{thr} + 0.5 - \mu_0}{\sigma_0 \sqrt{2}} \right) \\
\mathrm{above} &= \mathrm{Bin}(n_1, p_1) + \mathrm{Bin}(n_0, p_0)
\end{aligned}
```

The window uses the scenario density $`\rho`$, not the realized density of one tick.

## bank.py

`DatapathBank` adds no equations of its own.

- On reset, each lane's PRBS start position is drawn as $`\lfloor u \cdot p \rfloor`$ with $`u`$ uniform in [0, 1) and $`p`$ the period.
- `DatapathBank.physics_transmit_bits` broadcasts the density and the traffic switch to one value per lane (a number switches traffic on at 0.5 or more), calls `physics_transmit_patterns`, adds the tick's $`n_1`$ and $`n`$ to the running sums, and returns $`\rho_\mathrm{out}`$.
- `DatapathBank.physics_accumulate_receiver_errors` calls `physics_accumulate_lane_errors` with $`\mathrm{OMA}_\mathrm{tx}`$ and the $`n`$ of the last transmit call.
- `DatapathBank.physics_sample_threshold_window` broadcasts $`\mu_1, \mu_0, \sigma_1, \sigma_0`$, $`c_\mathrm{thr}`$ and $`\rho`$ per lane and calls `physics_monitor_bit_windows`.
- `physics_sample_monitor_window` gets $`\mu_1, \mu_0, \sigma_1, \sigma_0`$ from the monitor bank in [../sensors/](../sensors/README.md) at the sampler bandwidth, then calls `DatapathBank.physics_sample_threshold_window`.
- `io_release_lane_counts` returns the ones and bits summed since the last release, the last delivered error count and the last sampler result.
