# 6. A worked experiment

One experiment from setup to result.

**The question:** ring 0 loses its data signal for 2 ms. Does it recover, and does its neighbour notice?

Rings are numbered 0 to 7 in files. Ring 0 is the first ring the light meets. The numbers below come from the run recorded when this example was written, in December 2026.

## Set it up

The whole experiment is one file, [walkthrough-pulse.yaml](../../experiments/walkthrough-pulse.yaml). This part describes the disturbance:

```yaml
scenario:
  name: squelch          # remove the data swing
  params:
    rings: [0]           # which ring
    t_on_s: 0.006        # start, in seconds
    t_off_s: 0.008       # end
    residual_swing: 0.0  # fraction of the swing that remains
```

The run lasts 12 ms. The first 5 ms are ignored in the score, so the controller can settle.

## Run it

```sh
.venv/bin/mrm run experiments/walkthrough-pulse.yaml --threads 2
```

The command prints the folder that holds the results. To open a replay, put that folder in place of `RUN`:

```sh
.venv/bin/python webviz/export_run.py RUN
```

## Read it

This is the relative modulation: bright level minus dim level, divided by the power entering the ring.

| Time | Ring 0 | Ring 1 |
| --- | ---: | ---: |
| 5.5 ms, before | 0.2425 | 0.2421 |
| 7.0 ms, during | 0.0000 | 0.2421 |
| 10.5 ms, after | 0.2425 | 0.2421 |

Ring 0 loses its data completely and gets it all back. Ring 1 does not notice.

The score for the same run adds two more numbers:

| Score for ring 0, 5 to 12 ms | Value |
| --- | ---: |
| Average relative modulation | 0.173 |
| Largest lock error | 17.7 pm |
| Locked at the end | yes |

**The lesson:** "locked at the end" is true, yet the ring left its 5 pm band and sent no data for 2 ms. Look at the trace over time as well as the final state.

## Change one thing

| Question | Change | What happened |
| --- | --- | --- |
| What if a quarter of the swing remains? | `--set scenario.params.residual_swing=0.25` | Modulation at 7 ms is 0.061 instead of 0 |
| What if the resonance is split by 7 GHz? | Run [the sweep](../../experiments/walkthrough-pulse-sweep.yaml) | Average modulation falls slightly, from 0.173 to 0.171 |
| What if the signal returns gradually, over 2 ms? | Use the [recovery ramp](../../experiments/walkthrough_recovery_ramp.py) | Modulation at 9 ms is 0.115 instead of 0.242 |
| What about chips with manufacturing errors? | Run [the eight-chip version](../../experiments/walkthrough-pulse-mc.yaml) | Ring 0's average ranges from 0.007 to 0.187. Five of eight chips end fully locked |

For the recovery ramp, the helper file has to be on Python's path:

```sh
PYTHONPATH=experiments .venv/bin/mrm run experiments/walkthrough-pulse.yaml \
  --set 'scenario.name=walkthrough_recovery_ramp:gradual_recovery'
```

The last row of the table is the useful one. The nominal chip recovers perfectly, and three of eight realistic chips do not. Eight chips are still far too few to estimate a failure rate.

## Next steps

- Write your own: [Experiment guide](../../experiments/README.md)
- Understand every number in the output: [Read a result](../how-to/READ-A-RESULT.md)
- See what the engine does at each step: [How a run works](../reference/HOW-A-RUN-WORKS.md)
