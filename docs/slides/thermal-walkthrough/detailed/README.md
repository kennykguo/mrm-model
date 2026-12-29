# The thermal model, step by step
Start with one RC circuit, add cells until the network is complete, then let the heat depend on temperature and solve it.
Numbers are for ring D of the Lightmatter 2026 eight-ring transmitter. Temperatures in steps 13 to 17 are rises above the model's reference temperature, with the laser set 250 GHz above the ring's resonance there.

## 1 · One RC circuit

### 01. A ring is a capacitor with a leak

Heat behaves like charge. A warm ring stores energy `C·(T − T_base)`, as a capacitor stores charge `C·V`. The oxide lets heat out in proportion to the temperature difference, as a resistor lets current through in proportion to voltage. The ODE is only bookkeeping: rate of stored heat = heat in − heat out.

![A ring is a capacitor with a leak, diagram](figures/walk-01-one-cell-diagram.png)

<img src="figures/walk-01-one-cell-math.png" width="520" alt="A ring is a capacitor with a leak, equations">

[Excalidraw file](excalidraw/01-one-cell.excalidraw)

### 02. What one cell does when the power turns on

At first all the power goes into storage, so the temperature climbs at `P/C`. As the ring warms, more leaks out. It settles at `R·P`, and reaches 63% of that after one time constant `τ = RC`.

![What one cell does when the power turns on, plot](figures/walk-02-one-cell-plot.png)

<img src="figures/walk-02-one-cell-math.png" width="520" alt="What one cell does when the power turns on, equations">

### 03. Moving one cell forward by a step h

The end temperature `x(h)` has two parts: the old heat that has not leaked away yet, and the new heat added during the step, where recent heat counts more. The power is only known at the two ends of the step, so we draw a straight line between them (linear interpolation). The integral then has an exact answer, with no error from the step size unless the real power is not a straight line. Temperature itself is never interpolated.

![Moving one cell forward by a step h, plot](figures/walk-03-step-plot.png)

<img src="figures/walk-03-step-math.png" width="520" alt="Moving one cell forward by a step h, equations">

## 2 · More cells

### 04. One cell is not enough

The small region near the ring heats first. The larger block of oxide and silicon around it heats later. That is two stores of heat, so two capacitors and two ODEs that share the heat flowing between them.

![One cell is not enough, diagram](figures/walk-04-two-stores-diagram.png)

<img src="figures/walk-04-two-stores-math.png" width="520" alt="One cell is not enough, equations">

[Excalidraw file](excalidraw/04-two-stores.excalidraw)

### 05. The two thermal modes

Two linked stores have exactly two ways of cooling that keep their shape. In the **fast mode** (3.18 µs), one is warm and the other cool, and they even out. In the **slow mode** (13.01 µs), both are warm and drain together into the substrate. Any cooling is a mix of the two. This lets us replace the linked circuit with two separate RC cells in series. The model stores those separate cells: the two times come from a published fit of a similar ring heater (imec), not from layers we drew ourselves.

![The two thermal modes, diagram](figures/walk-05-two-modes-diagram.png)

![The two thermal modes, plot](figures/walk-05-two-modes-plot.png)

<img src="figures/walk-05-two-modes-math.png" width="520" alt="The two thermal modes, equations">

[Excalidraw file](excalidraw/05-two-modes.excalidraw)

### 06. One complete heat path

The real path adds one cell on each side of the two modes: 0.4 µs for the waveguide core itself, used only when the heat starts inside it (light or junction), and 3 ms for the package. Each bump in the curve is one cell filling up.

![One complete heat path, diagram](figures/walk-06-full-path-diagram.png)

![One complete heat path, plot](figures/walk-06-full-path-plot.png)

<img src="figures/walk-06-full-path-math.png" width="520" alt="One complete heat path, equations">

[Excalidraw file](excalidraw/06-full-path.excalidraw)

## 3 · The whole network

### 07. All the heat sources of one ring

The heat equation is linear, so temperature rises from different sources add. Each source gets its own chain of cells, and the ring temperature is the sum.

![All the heat sources of one ring, diagram](figures/walk-07-one-ring-diagram.png)

<img src="figures/walk-07-one-ring-math.png" width="520" alt="All the heat sources of one ring, equations">

[Excalidraw file](excalidraw/07-one-ring.excalidraw)

### 08. Heat from the other rings

A neighbour's heat arrives through one slow cell. The next ring feels 3% of what the heated ring feels, and every farther ring 1.5%. It takes milliseconds instead of microseconds.

![Heat from the other rings, diagram](figures/walk-08-other-rings-diagram.png)

<img src="figures/walk-08-other-rings-math.png" width="520" alt="Heat from the other rings, equations">

[Excalidraw file](excalidraw/08-other-rings.excalidraw)

### 09. The entire thermal network

This is the full circuit: 34 heat sources, 25 temperatures, and one chain of cells for every pair. That is 850 chains and 970 RC cells, each obeying the same ODE as step 1. The plot shows how strongly each source heats each place once settled; the dark diagonals are rings heating themselves.

![The entire thermal network, diagram](figures/walk-09-network-diagram.png)

![The entire thermal network, plot](figures/walk-09-network-plot.png)

<img src="figures/walk-09-network-math.png" width="520" alt="The entire thermal network, equations">

[Excalidraw file](excalidraw/09-network.excalidraw)

## 4 · Power that depends on temperature

### 10. The heater

So far the powers were given. The heater's is not: its resistance rises as it warms, so at a fixed voltage its power falls. This feedback is negative, so it is always stable, and it has a closed-form solution.

![The heater, diagram](figures/walk-10-heater-diagram.png)

<img src="figures/walk-10-heater-math.png" width="520" alt="The heater, equations">

[Excalidraw file](excalidraw/10-heater.excalidraw)

### 11. Data switching

Each bit change charges or discharges the junction, and the resistance turns that energy into heat. Within one step this power is fixed.

![Data switching, diagram](figures/walk-11-switching-diagram.png)

<img src="figures/walk-11-switching-math.png" width="520" alt="Data switching, equations">

[Excalidraw file](excalidraw/11-switching.excalidraw)

### 12. Absorbed light

This is the hard one. Temperature moves the resonance, the resonance sets how much light is absorbed, and absorbed light sets the temperature. There is no closed-form solution, and the feedback can be positive.

![Absorbed light, diagram](figures/walk-12-self-heating-diagram.png)

<img src="figures/walk-12-self-heating-math.png" width="520" alt="Absorbed light, equations">

[Excalidraw file](excalidraw/12-self-heating.excalidraw)

## 5 · Where can the ring settle?

### 13. Heat in against heat out

The graph is the ODE drawn as two curves. The orange curve is the heat in: the absorbed light, which peaks when the ring's resonance sits on the laser. The green line is the heat out, straight because leakage is proportional to temperature. The gap between them is `C·dT/dt`. Where they cross, the temperature stops changing.

![Heat in against heat out, plot](figures/walk-13-balance-plot.png)

<img src="figures/walk-13-balance-math.png" width="520" alt="Heat in against heat out, equations">

### 14. One, two or three crossings

Other heat slides the green line sideways. **One:** the line misses the peak, so there is a single settled temperature. **Two:** the line just touches the peak. This is the borderline case. **Three:** the line cuts through the peak. The outer two are stable and the middle one is not: a tiny push there grows.

![One, two or three crossings, plot](figures/walk-14-crossings-plot.png)

<img src="figures/walk-14-crossings-math.png" width="520" alt="One, two or three crossings, equations">

### 15. Which one the ring picks

Plotting every crossing against the other heat gives an S shape. Between the two folds the ring can be cold or hot, and it stays on the branch it came from. Past a fold that branch is gone, and the ring jumps.

![Which one the ring picks, plot](figures/walk-15-branches-plot.png)

<img src="figures/walk-15-branches-math.png" width="520" alt="Which one the ring picks, equations">

## 6 · Solving it

### 16. The equation for one step

Combine the step formula (step 3) with the absorbed light (step 12) and everything known goes into `T_other`. One unknown is left: the ring temperature at the end of the step. Energy limits where it can be. The ring cannot absorb less than nothing or more than `P_max`, so the answer lies in the shaded range.

![The equation for one step, plot](figures/walk-16-step-equation-plot.png)

<img src="figures/walk-16-step-equation-math.png" width="520" alt="The equation for one step, equations">

### 17. Newton, made safe

Plain Newton follows the tangent to zero. Here it jumps straight over the hot answer and ends up on the cold one, 15 K away, which the real ring would not do. The model instead asks how sharply the curve could possibly bend, and steps only as far as the earliest place it could cross zero. It therefore always finds the first answer reached from where the ring already was. The bounded steps shown here match the model's own solver: 6 steps, 23.17 K.

![Newton, made safe, plot](figures/walk-17-newton-plot.png)

<img src="figures/walk-17-newton-math.png" width="520" alt="Newton, made safe, equations">

### 18. One ring, one step

Put together: add up the known heat, solve this ring, store the heat in its cells, and pass the remaining light to the next ring.

![One ring, one step, diagram](figures/walk-18-one-step-diagram.png)

<img src="figures/walk-18-one-step-math.png" width="520" alt="One ring, one step, equations">

[Excalidraw file](excalidraw/18-one-step.excalidraw)

### 19. The whole bank

Light runs along the bus, so rings are solved in order A to H. Heat from other rings' light uses the previous step's value. For steps longer than one tick, a second pass repeats the solve with the updated values.

![The whole bank, diagram](figures/walk-19-passes-diagram.png)

<img src="figures/walk-19-passes-math.png" width="520" alt="The whole bank, equations">

[Excalidraw file](excalidraw/19-passes.excalidraw)

### 20. The entire thermal model

970 copies of the RC circuit from step 1, fed by powers, with two loops closed around them: the heater's resistance and the ring's absorbed light.

![The entire thermal model, diagram](figures/walk-20-whole-model-diagram.png)

<img src="figures/walk-20-whole-model-math.png" width="520" alt="The entire thermal model, equations">

[Excalidraw file](excalidraw/20-whole-model.excalidraw)
