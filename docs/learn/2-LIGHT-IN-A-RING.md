# 2. Light in a ring

How a ring blocks one colour of light, and how moving that colour carries data.

## A ring traps its favourite colours

Light on the bus leaks a little into the ring where the two waveguides nearly touch. It travels around and meets new light leaking in.

If the trip around the ring holds a whole number of wavelengths, each lap arrives in step with the last and light builds up. That is a **resonance**. At any other wavelength the laps fall out of step, and the light stays on the bus.

With ring circumference $`L`$ and effective index $`n_\mathrm{eff}`$ (how much the waveguide slows the light), the resonant wavelengths $`\lambda_m`$ satisfy

```math
m\,\lambda_m = n_\mathrm{eff}\,L, \qquad m = 1, 2, 3, \ldots
```

Here $`m`$ is about 79. Because $`m`$ can be any whole number, one ring has many resonances. They repeat every 1.8 THz, the **free spectral range**.

![Several wave patterns fit a whole number of waves around the same ring, giving repeated resonance peaks](../pictures/repeated-resonances.png)

## Two ways out

| Port | What comes out | Used for |
| --- | --- | --- |
| **Through** | Light that stays on the bus. It dips at resonance. | Carrying the data |
| **Drop** | A small sample of the light in the ring. It peaks at resonance. | The monitor |

Write $`t_1, t_2`$ for the fraction of field that passes straight by each coupler, $`a`$ for the fraction of field surviving one lap, and $`\phi`$ for the phase gained in one lap. The fractions of power at the two ports are

```math
T = \left\lvert\frac{t_1 - a\,t_2\,e^{-i\phi}}{1 - a\,t_1 t_2\,e^{-i\phi}}\right\rvert^2,
\qquad
D = \frac{(1-t_1^2)(1-t_2^2)\,a}{\left\lvert 1 - a\,t_1 t_2\,e^{-i\phi}\right\rvert^2}
```

The shared denominator is the sum over all laps. It is smallest at resonance, where $`e^{-i\phi}=1`$, so the light in the ring is strongest there.

In the default device about 9.4% of the power crosses the first coupler and 0.15% crosses the second, so the monitor takes only a trace of the light.

## How moving a resonance makes data

Keep the laser still and nudge the resonance. The laser now sits at a different height on the dip, so the light passing through changes. Two voltages give two positions, and so a bright level and a dim level.

![Through and drop power of one ring for the two data voltages](../slides/model-appendix/figures/model-01-ring.png)

The red arrow is the **optical modulation amplitude**: bright level minus dim level. It is large only where the dip is steep, on one side of the resonance. Exactly on resonance, or far from it, the two levels are nearly equal and the data vanishes. **So the ring must be parked on the slope of the dip.**

The distance from laser to resonance is the **detuning**,

```math
\Delta\lambda = \lambda_\mathrm{resonance} - \lambda_\mathrm{laser}
```

The default controller parks the ring at about +125 pm: the resonance sits on the long-wavelength side of the laser. Page 3 explains why that side is the safe one.

## Eight rings on one bus

The light passes ring A, then B, and so on to H. The eight lasers are 400 GHz apart and each ring takes one. Every ring still touches every colour slightly, so the simulator follows all eight colours past all eight rings in order.

This matters when something goes wrong. A ring that drifts onto its neighbour's colour steals light from every ring after it.

## A detail that is off by default

Rough walls can reflect some light backwards around the ring. If enough is reflected, one dip splits into two. The splitting of the Lightmatter 2026 eight-ring transmitter has not been published, so the default assumes none. A 7 GHz value borrowed from a different chip is available for comparison.

**In the code:** [ring equations](../../mrm/plant/optical/README.md) · [optical phase and resonance shifts](../../mrm/plant/README.md)

Next: [3. Heat](3-HEAT.md)
