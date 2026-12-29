# scoring

Measures lock behaviour and link performance while the simulation runs. The compiled tick calls `packing_accumulate_world_scores` and `packing_record_step` at the end of every step ([../tick/endpoint.py](../tick/endpoint.py)); the results are turned into run metrics afterwards. [../metrics.py](../metrics.py) re-exports everything here.

Detuning is resonance wavelength minus declared line wavelength, positive on the red side. Lock error is detuning minus a chosen reference. A step of h ticks counts its end-of-step values h times.

## Files

| File | What it does |
| --- | --- |
| [fields.py](fields.py) | Names and indices of the truth fields, the float and integer accumulators, and the packed settings. No equations. |
| [settings.py](settings.py) | `MetricsSpec` (thresholds, lock reference, bit error rate (BER) window, histogram bins) and `MetricsState` (allocates the accumulators and histogram edges). |
| [accumulate.py](accumulate.py) | The per-step update of every accumulator, the lock state machine and the histogram binning. |
| [records.py](records.py) | Trace windows: reduce a truth field over a fixed number of ticks to a mean, min, max or last value. |
| [results.py](results.py) | Converts the accumulators into per-ring and per-world run metrics. |
| [full_trace.py](full_trace.py) | Recomputes the same metrics from a full per-tick trace in NumPy, as an independent check. |

## Symbols

| Symbol | Meaning | Unit |
| --- | --- | --- |
| $`d`$ | detuning at the end of the step | m |
| $`e`$ | lock error, $`d - d_\mathrm{ref}`$ | m |
| $`h`$ | ticks covered by the step | ticks |
| $`\Delta t`$ | plant tick | s |
| $`\theta`$, $`\theta_h`$ | lock threshold and hysteresis | m |
| $`N`$ | scored ticks of the ring, $`\sum h`$ | ticks |

## settings.py

| Function | What it computes |
| --- | --- |
| `MetricsSpec.packing_reference_detuning` | $`d_\mathrm{ref} = 0`$ for the `line` and `oracle` references (the kernel fills in the oracle's), `lock_target_pm` $`\cdot 10^{-12}`$ for `target` |
| `MetricsState.assembly_score_buffers` | histogram grid: fine half-width $`W_f = \lceil 2 \, \mathrm{FWHM}_\mathrm{max} / b_f \rceil \, b_f`$, coarse half-width $`\max(\tfrac{1}{2}\mathrm{FSR}_\mathrm{max}, W_f + b_c)`$ (FWHM is the full linewidth of the resonance, FSR the free spectral range), $`n_f = \mathrm{round}(2 W_f / b_f)`$ fine bins, $`n_c = \lceil (W_c - W_f) / b_c \rceil`$ coarse bins per side, plus one underflow and one overflow bin; BER window in ticks from `ber_sample_period_s` |

## accumulate.py

`packing_accumulate_world_scores`, per ring and step:

| Quantity | Update |
| --- | --- |
| detuning sums | $`\sum d \, h`$, $`\sum d^2 h`$, $`\max \lvert d \rvert`$ |
| lock error | $`\sum e^2 h`$, $`\max \lvert e \rvert`$; time above each extra threshold adds h when $`\lvert e \rvert`$ exceeds it |
| lock entry | unlocked to locked when $`\lvert e \rvert \le \theta`$ the first time, $`\lvert e \rvert \le \theta - \theta_h`$ on later entries |
| lock exit | locked to unlocked when $`\lvert e \rvert > \theta`$; starts an excursion of length h |
| excursions | counted only after the first lock; a finished excursion of n ticks goes to bin $`\lfloor \log_2 n \rfloor`$ (capped at the last bin) |
| order hop | a relock on a different resonance order than the previous lock; order changes are also counted regardless of lock |
| wrong line | ticks on a wrong line, and one event per run of consecutive wrong steps |
| optical modulation amplitude (OMA) and absorbed power | $`\sum \mathrm{relOMA} \, h`$, $`\sum \mathrm{oracle} \, h`$, $`\sum \mathrm{oracle}_\mathrm{unr} \, h`$, $`\sum P_\mathrm{abs} h`$ |
| expected errors | $`E \leftarrow E + \mathrm{BER} \cdot n_\mathrm{bits}`$ (zero when no bits were sent) |
| BER window | when a window completes, $`\mathrm{BER}_\mathrm{win} = \sum E / \sum n_\mathrm{bits}`$; the maximum is kept and windows above the limit are counted |
| heater energy | $`\sum P_H \, h \, \Delta t`$ (J) |
| rail time | h added while the register is at or above the high code, or at or below the low code |
| peak slew | at each command latch, $`\lvert c - c_\mathrm{prev} \rvert / ((k - k_\mathrm{prev}) \Delta t)`$ (codes/s), maximum kept |
| monitor extremes | running min and max of the monitor current (A) |

`helper_detuning_edge` and `helper_detuning_bin` place $`d`$ in half-open bins: edges $`-W_f - b_c j`$ on the left, $`-W_f + b_f j`$ in the centre, $`W_f + b_c j`$ on the right. The bin index from the floor division is corrected by one if it disagrees with those edges.

## records.py

| Function | What it computes |
| --- | --- |
| `packing_record_step` | per window of D ticks: mean $`= \sum v \, h / \sum h`$, min, max, or the last value; a sample is written when the window reaches D ticks |
| `RecordSet.packing_completed_windows` | end time of sample i, $`t_i = (k_0 + D (i + 1)) \Delta t`$ |
| `RecordSet.assembly_record_buffers` | $`\lfloor n_\mathrm{ticks} / D \rfloor`$ slots per record; refuses more than 2 GiB of buffers |

## results.py

`packing_run_scores`, per ring:

| Metric | Equation |
| --- | --- |
| mean and rms detuning | $`\sum d h / N`$, $`\sqrt{\sum d^2 h / N}`$, reported in pm |
| rms lock error | $`\sqrt{\sum e^2 h / N}`$ (pm) |
| durations | tick counts times $`\Delta t`$ |
| first lock, time to lock | $`(k_\mathrm{first} - k_0) \Delta t`$; $`(k_\mathrm{last} - k_0) \Delta t`$ if still locked at the end, else NaN |
| longest excursion | the larger of the longest finished excursion and an unfinished one at the end |
| mean relOMA | $`\sum \mathrm{relOMA} \, h / N`$, also as $`10 \log_{10}`$ (dB) |
| OMA penalty | $`10 \log_{10}(\sum \mathrm{oracle} \, h / \sum \mathrm{relOMA} \, h)`$ (dB), and the same with the unrestricted oracle |
| mean BER | $`\sum E / \sum n_\mathrm{bits}`$, NaN without traffic |
| heater range used | $`c_\mathrm{max} - c_\mathrm{min}`$ including the initial register |

The `world` block reduces over rings: maxima for detuning and code range, sums for event counts, expected errors and unlocked time.

## full_trace.py

`validation_scores_from_full_trace` replays the lock state machine tick by tick on `(T, B, N)` arrays and computes the same metrics with plain means and sums (every tick has weight 1). BER windows are groups of `width` consecutive ticks; a trailing partial window is ignored. It does not call the streaming kernel, so agreement between the two is a real check.
