# 3. Heat

Why temperature moves a ring's resonance, and how light can heat its own ring.

## Warm silicon slows light

Silicon's refractive index rises with temperature. This is the thermo-optic effect. A higher index stretches the optical path around the ring, so the resonance moves to a longer wavelength:

```math
\frac{d\lambda}{dT} \approx 65\ \mathrm{pm/K}\ \text{at 25 °C, rising to } 74\ \mathrm{pm/K}\ \text{at the operating temperature}
```

This is how the heater tunes the ring. The default ring is built 7.6 nm short of its laser, and about 19 mW of heater power would close that gap. The same effect makes every other source of heat a disturbance.

## Heat arrives at several speeds

Switch on a heater and the ring does not jump to its new temperature. Some heat stays in the thin silicon, some spreads into the glass, some warms the whole chip. The model adds a few simple exponentials, one for each stage:

```math
\Delta T(t) = P \sum_j R_j\left(1 - e^{-t/\tau_j}\right)
```

$`P`$ is the power, $`R_j`$ the temperature rise per watt of stage $`j`$, and $`\tau_j`$ how long that stage takes. If you know circuits, each term is a resistor and capacitor charging.

![Ring temperature after a power step from its own heater, absorbed light and a neighbour's heater](../slides/model-appendix/figures/model-03-thermal.png)

| From | To the ring | Speed |
| --- | --- | --- |
| Its own heater | 5.7 K for each mW | Mostly 3 to 13 µs, with a small 3 ms tail |
| Light absorbed in the ring | 10 K for each mW | Starts within 0.4 µs |
| A neighbour's heater | 0.17 K for each mW | About 1.5 ms |

A neighbour's effect looks small, but 1 mW next door still moves this ring by about 13 pm. That is more than twice the 5 pm lock band.

## Light heats its own ring

This is the most important idea on the page.

Light is strongest inside the ring at resonance, and part of it is absorbed and becomes heat. Heat moves the resonance, which changes how much light is absorbed, which changes the heat. The ring is in a feedback loop with itself.

![Loop from absorbed power to ring temperature, resonance, detuning and circulating light](../pictures/self-heating-loop.png)

What happens depends on which side of the laser the resonance sits.

| Resonance position | A little extra warmth... | Result |
| --- | --- | --- |
| Longer wavelength than the laser (**warm side**) | moves it further away, so it absorbs less and cools | Corrects itself |
| Shorter wavelength than the laser (**cold side**) | moves it closer, so it absorbs more and warms further | Can run away |

That is why controllers park the ring on the warm side.

## Two temperatures for one heater setting

When the light is strong enough the loop has two stable answers. In the figure, the red curve is heat from absorbed light. The black line is the heat the ring can shed beyond what its heater supplies. Wherever they cross, the temperature can hold steady.

![Absorbed heat and heat removal against ring temperature, with two stable points and one unstable point](../slides/model-appendix/figures/model-04-selfheat.png)

The middle crossing is unstable: any nudge sends the ring to one of the others. Which one it reaches depends on its history. Turn the heater down slowly and the ring stays on the hot branch until that branch ends, then drops suddenly to the cold one.

![The ring's steady temperature against heater input, with a hot branch, a cold branch and sudden jumps between them](../pictures/sudden-jumps.png)

The default device has enough light for this to happen. Falling off the hot branch is the main way a ring loses its lock.

## How the simulator handles it

Temperature depends on absorbed light, and absorbed light depends on temperature. At each 1 µs step the simulator searches for the temperature at which both agree, rather than using the previous step's light. The old value would make the solution oscillate.

**In the code:** [heat paths and the self-heating solve](../../mrm/plant/heat/README.md)

Next: [4. Voltages and sensors](4-VOLTAGES-AND-SENSORS.md)
