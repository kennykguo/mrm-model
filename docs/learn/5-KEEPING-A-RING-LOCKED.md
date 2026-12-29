# 5. Keeping a ring locked

How feedback holds a ring beside its laser, and the ways it fails.

## The job

Hold the resonance at a chosen detuning (distance from the laser), about +125 pm, using a heater that takes microseconds and a photodiode that does not measure detuning. Being within 5 pm counts as **locked**.

## The simplest controller that works

1. **Find the peak.** Sweep the heater and note the largest monitor reading. That is the resonance.
2. **Choose a target.** Take 70% of the peak, on the warm side. This parks the ring on the slope.
3. **Hold it.** If the reading is above target the ring is too close to the laser, so add heat. If it is below, remove heat.

![Sweep the heater, measure the peak, and choose a fraction of it as the target](../pictures/choosing-a-target.png)

Step 3 is proportional-integral feedback. With error $`e`$ at each update, the heater code $`u`$ is

```math
u = K_p\,e + K_i \int e\,dt
```

The first term reacts to the error now. The second keeps adjusting until the error is gone, which is what cancels a steady disturbance. In this project the controller is called `pi_lock`. It updates every 10 µs.

## How everything fits in time

![Data bits, 1 µs simulation steps and 10 µs controller updates drawn on one time axis](../pictures/time-scales.png)

| What | How often |
| --- | --- |
| One bit | 20 ps |
| One simulation step | 1 µs |
| One monitor reading | 4 µs |
| One controller update | 10 µs |
| Heat from the ring's own heater | 3 to 13 µs |
| Heat from a neighbour | about 1.5 ms |

The heater responds about as fast as the controller updates. Pushing harder therefore does not help: the loop would overshoot and oscillate.

## Four ways to lose the lock

| What happens | Why |
| --- | --- |
| **The target goes out of date** | The laser dims by 20%. The old target is now 88% of the new peak, so the controller moves the ring too close to resonance. |
| **The ring falls off the hot branch** | The ring crosses to the cold side and its self-heating collapses. The resonance jumps away in microseconds. |
| **The heater runs out of range** | A neighbour supplies so much heat that the ring needs less than zero from its own heater. No controller can fix that. |
| **The ring locks to the wrong laser** | After a sweep, the nearest resonance may belong to another colour. The reading looks perfect while the data goes to the wrong place. |

## Better ideas, and what they cost

| Idea | Gains | Costs |
| --- | --- | --- |
| Wobble the heater and watch the response | Finds the slope without knowing the laser power | The wobble itself moves the ring |
| Wobble the data voltage instead | Much faster than heat | Uses up some of the data swing |
| Predict with a model of the heat | Reacts before the error grows | Only as good as the model |
| Tune the rings one after another | Avoids wrong colours at start-up | Takes longer to start |

How these compare in simulation: [Controller comparison](../results/CONTROLLER-COMPARISON.md). How one controller handles a sudden loss of light: [Recovery after a loss of light](../results/LIGHT-LOSS-RECOVERY.md).

**In the code:** [controllers and their equations](../../mrm/control/README.md) · [template for your own](../../examples/controllers/README.md)

Next: [6. A worked experiment](6-A-WORKED-EXPERIMENT.md)
