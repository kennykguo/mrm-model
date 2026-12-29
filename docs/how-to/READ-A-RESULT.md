# Read a result

Every run writes one folder. This page explains its files and its main numbers.

## Files in a run folder

Open them in this order.

| File | What it tells you |
| --- | --- |
| `report.txt` | A summary. Start here. |
| `metrics.json` | Every score, for each chip and ring |
| `trace.h5` | Signals over time. The axes are time, chip, ring. |
| `experiment.resolved.yaml` | Every setting actually used, after defaults and overrides |
| `manifest.json` | Code version, random seeds and the values drawn for each chip |
| `inputs/` | A copy of the files you wrote |

To repeat a run exactly, use `.venv/bin/mrm rerun` followed by the folder.

## Main numbers

| Number | Meaning | Watch out for |
| --- | --- | --- |
| **Detuning** | Resonance wavelength minus laser wavelength, in picometres (pm) | Normally about +125 pm, not zero |
| **Lock error** | Detuning minus the ring's own steady operating point | An experiment may choose a different reference. Check it before comparing two runs. |
| **Locked at the end** | The last instant only | Hides anything that went wrong earlier |
| **Relative modulation** (`reloma`) | Optical modulation amplitude (bright minus dim level), divided by the light entering the ring | Averages include any outage |
| **Bit error ratio** (BER) | Predicted fraction of wrong bits | Its worst-window version needs 2 s of data. Shorter runs report "unavailable". |
| **Time to lock** | Start of the final unbroken locked period | Infinite if any ring ends unlocked |

A name such as `reloma@100:mean` means "relative modulation, averaged over each 100 steps". With 1 µs steps that is one point every 0.1 ms, stamped with the end of its window. `last` keeps only the final value, and the minimum and maximum versions keep the extremes.

## Runs over many chips

Each simulated chip is called a **world**. All eight rings inside a world affect each other. Different worlds never do.

Averages can mislead. In the worked example five of eight chips lock, in 3.80 ms on average. The other three never do, so the overall mean time is infinite. Read the number of chips that locked first, and the average second.

Chips with a deliberately extreme assumption, called **corners**, are counted separately from randomly drawn chips.

## Troubleshooting

When a result surprises you:

1. **Look at the trace**, not only the score. Check that you have the right chip and ring.
2. **Check the settings** in `experiment.resolved.yaml`. An override may have changed more than you meant.
3. **Check the source** of any device value that matters. [Trace a number](TRACE-A-NUMBER.md)
4. **Check the known problems.** [Known limitations](../results/KNOWN-LIMITATIONS.md)

Two messages are expected:

- **A heating warning when you print the device table.** The ring has enough light to have two steady temperatures. This is expected for the default device. [Why](../learn/3-HEAT.md#two-temperatures-for-one-heater-setting)
- **A fit error in a temperature disturbance.** You asked for a temperature, but the simulator can only switch a heater. It finds the heater power that comes closest. A heater can warm a ring quickly but cannot cool it, so some error always remains. [Fit method](../../mrm/scenarios/heater_fit/README.md)
