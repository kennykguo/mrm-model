# Estimate run time

Add `--dry-run` to any run command. It prints the number of chips and steps, the memory needed and the expected time, without running anything.

```sh
.venv/bin/mrm run experiments/walkthrough-pulse-mc.yaml --threads 2 --dry-run
```

The estimate is based on timings from an eight-core Apple M2 whose compiled code was already cached. The first run on a new machine also compiles the code, which can take several minutes.

Threads divide the work by chip. Extra threads do nothing for a run with one chip.

## Time your own machine

```sh
.venv/bin/python tools/perf_bench.py --cases b1 --ticks 3000 --reps 3
```

`b1` is the benchmark case with one chip. The command runs 3,000 steps, three times.
