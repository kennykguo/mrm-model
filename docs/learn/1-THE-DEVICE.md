# 1. The device

What the simulated chip does, and why it needs a controller.

## What it does

A data centre can move information between chips as light in a fibre. One fibre can carry many colours at once, and each colour can carry its own data. This chip puts the data on.

Eight lasers of slightly different colour share one waveguide, called the **bus**. Beside the bus sit eight silicon rings, each 13.5 µm across. Each ring is tuned to one laser and acts as a shutter for it: light on, light off, 50 billion times a second.

![Eight rings on a shared bus, with ring D enlarged to show its driver, heater, monitor photodiode and heat path](../pictures/ring-bank.png)

Each ring has three attachments.

| Part | Job |
| --- | --- |
| A **junction** in the ring's waveguide | Takes the data voltage and shifts the ring's colour very slightly, very fast |
| A **heater** | Shifts the ring's colour by a lot, slowly |
| A **monitor** photodiode | Reports how much light is circulating in the ring |

## Why it is hard to operate

A ring works only when its own colour, its **resonance**, sits right beside its laser's colour. Three numbers show how tight that is.

| Quantity | Default device |
| --- | ---: |
| Width of the resonance | 340 pm (picometres) |
| Shift caused by 1 °C | 65 to 74 pm |
| Error allowed by the usual lock test | 5 pm |

So 5 pm is about 0.07 °C. The ring runs roughly 110 °C above its surroundings while its neighbours, the electronics and the light itself keep changing the heat around it. Left alone it would drift away at once. A controller must read the monitor and adjust the heater thousands of times a second.

That feedback loop is what this project is for: **simulate the chip well enough to design and compare the controllers that keep it working.**

## What is simulated

The simulator joins five pieces. The next pages take them one at a time.

1. **Light** travels past eight rings in turn. [Page 2](2-LIGHT-IN-A-RING.md)
2. **Heat** spreads from the heaters, the electronics and the absorbed light. [Page 3](3-HEAT.md)
3. **Electronics** drive the data and the heaters, and read the monitors. [Page 4](4-VOLTAGES-AND-SENSORS.md)
4. **A controller** sees only the sensor readings and sets the heaters. [Page 5](5-KEEPING-A-RING-LOCKED.md)
5. **A scenario** disturbs the chip: a heater nearby switches on, or the laser dims. [Page 6](6-A-WORKED-EXPERIMENT.md)

## Relation to a real chip

The default device is modelled on the eight-ring transmitter that Lightmatter published in 2026. Only some of its properties are public. The rest come from an earlier Lightmatter test chip, from other published work, from field calculations, or from stated assumptions. Every value records which. [Trace a number](../how-to/TRACE-A-NUMBER.md)

The result is a useful place to compare controllers. It is not yet an accurate copy of that chip. [Comparison with hardware](../results/HARDWARE-COMPARISON.md)

Next: [2. Light in a ring](2-LIGHT-IN-A-RING.md)
