# How long will my experiment take?

From the repository root, run the same experiment command with `--dry-run`. It estimates worlds, ticks, memory and wall time from your scenario and duration. The timing reference is a measured workload on an eight-core Apple M2 with a warm compilation cache. A new machine, different controller or cold cache can change elapsed time. [Estimate assumptions](../../mrm/sim/experiments/settings.py) · [Original timings, section 8.5](../../archive/docs/handoff/perf.md#85-timing-ac-power-low-power-mode-off-no-other-pytest-of-this-project-running)

```sh
.venv/bin/mrm run experiments/walkthrough-pulse-mc.yaml --threads 2 --dry-run
```

To measure the local cost of one world, run `.venv/bin/python tools/perf_bench.py --cases b1 --ticks 3000 --reps 3`. To see which part of one tick takes time on Apple Silicon, run `.venv/bin/python tools/perf_tick_prof.py --n 3000 --reps 3`. These checks have different workloads, so record the command, machine and world count with a timing. [Benchmark cases](../../tools/perf_bench.py) · [Tick profiler](../../tools/perf_tick_prof.py)

For the original before-and-after comparison, including changes to the heater and photodiode locations, use the [archived timing study](../../archive/docs/handoff/perf.md). The [engine guide](../ENGINE.md) explains how the current engine distributes worlds across threads.
