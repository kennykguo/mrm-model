# 4. Voltages and sensors

How data and heater commands reach a ring, and what the controller can measure.

## The data voltage: fast and small

A diode is built into the ring's waveguide and run in reverse. More reverse voltage pulls free charge out of the silicon, which raises its refractive index slightly, so the resonance moves to a longer wavelength.

The two data voltages are 0.40 V and 1.70 V. Between them the resonance moves 65 pm, about a fifth of its width. That is the whole data signal.

![Resonance shift and capacitance against reverse voltage, with the data swing shaded](../slides/model-appendix/figures/model-06-junction.png)

A bit lasts 20 ps, while heat takes microseconds. The simulator therefore does not follow each bit. At every step it solves the ring twice, once at each data voltage, and averages the heating by the fraction of ones. A separate tool handles questions about [the shape of a single bit](../how-to/RERUN-A-SOLVER-STUDY.md#shape-of-a-single-bit).

## The heater: slow and strong

The controller sends a whole number from 0 to 65,535, called a **code**. The electronics turn it into a voltage $`V`$, and the heater produces

```math
P = \frac{V^2}{R}
```

The voltage follows the code, so power follows the code squared: the same change in code does more at a high setting. The resistance $`R`$ also rises as the heater warms, which trims the power a little.

![Heater power against converter output, with and without the rise in resistance](../slides/model-appendix/figures/model-05-heater.png)

All eight heaters share one supply, limited to 0.2 W in the default device. A controller that asks for too much gets less on every ring.

## The monitor: what the controller sees

**The controller never sees the wavelength, the temperature or the detuning.** It sees a number from a photodiode on the drop port, and must infer the rest.

![Photodiode, averaging and converter chain, with dark current against temperature](../slides/model-appendix/figures/model-08-monitor.png)

Each reading averages 2 µs of light, arrives 2 µs late, and repeats every 4 µs. Four things make it hard to interpret.

| Problem | Why it matters |
| --- | --- |
| The reading has the same value on both sides of resonance | One number cannot say which side the ring is on |
| It scales with laser power | A dimmer laser looks just like a ring that has drifted |
| A warm photodiode gives current without light | Heat nearby looks like extra light |
| It contains noise | Small errors cannot be seen |

The thermometer on the chip helps little. It reports once each millisecond, and it is not at the ring.

## From light to bit errors

The receiver compares the bright and dim levels with its own noise. The further apart they are, the fewer mistakes it makes. The simulator turns the modulation amplitude into an error probability and counts errors over the 50,000 bits in each step.

![Received modulation and bit error ratio against laser position](../slides/model-appendix/figures/model-10-ber.png)

Errors rise steeply when the ring leaves its slope, and also when it sits exactly on resonance, where the two levels meet.

**In the code:** [data drive and heater](../../mrm/plant/drive/README.md) · [monitor and thermometer](../../mrm/plant/sensors/README.md) · [bits and errors](../../mrm/plant/traffic/README.md)

Next: [5. Keeping a ring locked](5-KEEPING-A-RING-LOCKED.md)
