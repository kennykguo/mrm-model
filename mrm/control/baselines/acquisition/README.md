# acquisition

The heater sweep that finds a resonance, measures its true peak from the stable side and then holds a set point on the red flank. [ramp_acquire.py](../ramp_acquire.py), [bitstat_lock.py](../bitstat_lock.py) and [wdm_supervisor.py](../wdm_supervisor.py) all drive the `RampFSM` defined here.

## Files

| File | What it does |
| --- | --- |
| [sweep_inputs.py](sweep_inputs.py) | The `RampParams` settings, the monitor block mean with valid and clip flags, and the check that the controller schedule is simultaneous. |
| [sweep.py](sweep.py) | `RampFSM`: the sweep and lock state machine for every world and ring at once. |
| [lock_slope.py](lock_slope.py) | Fits the monitor slope per heater code at the set point from the points recorded on the way down. |

## Symbols

| Symbol | Meaning | Unit |
| --- | --- | --- |
| $`T`$ | controller period, `spec.helper_period_s` | s |
| $`w`$ | normalized heater drive, $`w = (c / c_\mathrm{max})^q`$ with $`c`$ the heater code; $`q = 2`$ for voltage or current drive, $`q = 1`$ for power drive | 1 |
| $`y`$ | monitor block mean | analog-to-digital converter (ADC) codes |
| $`Y_\mathrm{fs}`$ | ADC full scale | ADC codes |
| $`y_\mathrm{bg}`$ | background: the monitor floor before the resonance | ADC codes |
| $`y_\mathrm{pk}, w_\mathrm{pk}`$ | peak level and drive measured on the down scan | ADC codes, 1 |
| $`\alpha`$ | target fraction of the peak height above background, default 0.5 | 1 |
| $`u`$ | lock integrator | codes |

## sweep_inputs.py

| Function | What it computes |
| --- | --- |
| `helper_monitor_mean_with_clip_flag` | $`y = \tfrac{1}{n} \sum_{m < n} y_m`$ over the samples released since the last step. A ring with no valid sample keeps the previous value. Also returns the valid mask and the ADC over-range flag |

`RampParams` defaults: the steps `dw_up`, `dw_down`, `dw_reapproach` are the nominal linewidth in drive units divided by 3.5, 10 and 5, or 0.004, 0.0015 and 0.003 without linewidth knowledge.

## sweep.py

`RampFSM.helper_update_acquisition` advances every ring one step. Rings without a valid sample hold. Because the monitor answers one period late, each reading is paired with the drive of the previous step.

| State | Rule |
| --- | --- |
| UP | $`w \leftarrow w + \Delta w_\mathrm{up}`$ each step, tracking the floor and the maximum. A resonance is found when the rise $`r = y_\mathrm{max} - y_\mathrm{floor} \ge d\, Y_\mathrm{fs}`$ (`detect_frac`) and $`y \le y_\mathrm{max} - \max(0.01\, Y_\mathrm{fs},\ p\, r)`$ (`drop_frac`), with the maximum inside the search window. A single step rise above $`j\, Y_\mathrm{fs}`$ (`jump_frac`) is counted as a bistable jump. Passing the window top by $`3 \Delta w_\mathrm{up}`$, or 4 steps at $`w = 1`$, restarts from the window bottom |
| DOWN | $`w \leftarrow w - \Delta w_\mathrm{down}`$, recording $`(w, y)`$. The peak is passed when the same rise and drop test holds against $`y_\mathrm{bg}`$. Then $`y_\mathrm{pk}`$ and $`w_\mathrm{pk}`$ are stored and the set point and slope are computed |
| REAPPROACH | $`w \leftarrow w + \Delta w_\mathrm{re}`$ until the ring is red of the peak again. Bistable ring: a new jump at or above the earlier jump drive minus $`4 \Delta w_\mathrm{up}`$. Otherwise: $`y_\mathrm{max} \ge y_\mathrm{bg} + 0.6\,(y_\mathrm{pk} - y_\mathrm{bg})`$ followed by $`y < y_\mathrm{max} - 0.01\, Y_\mathrm{fs}`$ |
| LOCK | the integral loop below |
| PARK | $`w \leftarrow \min(w + \Delta w_\mathrm{up},\ w_\mathrm{park})`$, then HOLD. The drive is approached from below so the ring has the same history as an up sweep |
| FAIL | parked at the window bottom; rearmed after `fail_rearm_s` when that is set |

The set point, written by `_helper_set_peak_target`:

```math
y_\mathrm{set} = y_\mathrm{bg} + \alpha\,(y_\mathrm{pk} - y_\mathrm{bg})
```

The lock is a pure integrator on the heater code. The loop gain per step is $`g = 2 \pi f_\mathrm{bw} T`$ (`lock_bw_hz`, default 3 kHz; the constructor refuses $`g \ge 1`$) and the integral gain is scaled by the measured slope $`s`$ (ADC codes per heater code, negative on the red side):

```math
\begin{aligned}
k_i &= \frac{g}{\lvert s \rvert} \\
u_k &= \mathrm{clip}\left(u_{k-1} + k_i\,(y_k - y_\mathrm{set}),\ c_\mathrm{min},\ c_\mathrm{max}\right)
\end{aligned}
```

The applied code is $`u`$ rounded. `integrator_saturated` is set when $`u`$ sits on either end of the code range.

Lock is declared lost after `lost_steps` consecutive readings with $`y < y_\mathrm{bg} + l\,(y_\mathrm{pk} - y_\mathrm{bg})`$ (`lost_frac`), or when the integrator has been saturated for more than `lost_steps`. The search window and stored peak drive are shifted by the drift the lock tracked, the next up sweep starts $`6 \Delta w_\mathrm{up}`$ below the peak, and a peak lower than `relock_height_frac` of the lost one is skipped as a foreign line. Retries are limited by `max_retries` and the count clears after `retry_reset_s` of lock.

In map mode (`helper_start_map_sweep`) each resonance found on the way up is recorded as an event (peak drive, peak level, floor level, floor drive) instead of being acquired.

| Function | What it computes |
| --- | --- |
| `RampFSM.physics_detuning_estimate_pm` | Lorentzian inversion of the locked reading: $`\hat{y} = \mathrm{clip}\left((y - y_\mathrm{bg}) / \max(y_\mathrm{pk} - y_\mathrm{bg}, 1),\ 10^{-3},\ 1\right)`$, detuning $`= \tfrac{1}{2}\, \mathrm{FWHM}\, \sqrt{1/\hat{y} - 1}`$ in pm. NaN outside LOCK or without linewidth knowledge |

## lock_slope.py

`helper_measure_lock_slope_code` takes the red branch of the down scan (the points before the maximum), finds the last crossing of $`y_\mathrm{set}`$ and uses a finite difference over two points below and three above it:

```math
s = \frac{\Delta y}{\Delta w} \cdot \frac{dw}{dc}, \qquad \frac{dw}{dc} = \frac{q\, x^{q-1}}{c_\mathrm{max}}, \quad x = w_c^{1/q}
```

with $`w_c`$ the middle of the fit interval. Without a crossing it uses the chord from the first point to the maximum. If neither gives a negative slope it falls back to half the peak height over the half width in codes:

```math
s = -\frac{0.5\,(y_\mathrm{max} - y_\mathrm{bg})}{\max(h_c, 1)}, \qquad h_c = \frac{\max(\lvert w_\mathrm{event} - w_\mathrm{max} \rvert,\ 4 \Delta w_\mathrm{down})}{dw/dc}
```
