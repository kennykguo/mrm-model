# Thermal model, step by step

One equation that grows: start with a single RC circuit, add every heat path, then close the loop. Labels and symbols only, and the only colours are the eight lasers. The longer version with numbers is in [detailed](detailed/README.md).

## Part 1: One RC circuit, stepped in time

### 1. A heated ring is a circuit

Heat is stored like charge and leaks away like current. Energy conservation gives the ODE. The arrow beside the capacitor is heat being stored, and the arrow beside the resistor is heat leaking away.

![A heated ring is a circuit](figures/walk-01-one-cell-diagram.png)

![Equations](figures/walk-01-one-cell-math.png)

Excalidraw: [file](excalidraw/01-one-cell.excalidraw), [clipboard](excalidraw/01-one-cell.clipboard.json)

### 2. Moving the circuit forward by one step

Solving the ODE gives the old heat that is left plus the new heat added. The power is known at both ends of the step, so join them with a straight line and the integral is exact.

![Moving the circuit forward by one step](figures/walk-02-step-plot.png)

![Equations](figures/walk-02-step-math.png)

## Part 2: From one cell to every heat path

### 3. One heat path is a few RC cells in series

One cell has one time constant, but the waveguide core, the device around it and the package warm at different speeds. So put one cell per speed in series. The same power goes through every cell and the temperature rises add. The device itself needs two cells, a fast one and a slow one. The `+ x −` marks are the temperature drop across a cell, like a voltage drop.

![One heat path is a few RC cells in series](figures/walk-03-one-path-diagram.png)

![Equations](figures/walk-03-one-path-math.png)

Why one cell is not enough:

![One cell against four](figures/walk-03-one-path-plot.png)

Excalidraw: [file](excalidraw/03-one-path.excalidraw), [clipboard](excalidraw/03-one-path.clipboard.json)

### 4. Where heat enters, and where temperature is read

Filled dots are where heat enters. Open rings are where temperature is read. The eight coloured arrows are the lasers.

![Where heat enters, and where temperature is read](figures/walk-04-sources-observers-diagram.png)

![Equations](figures/walk-04-sources-observers-math.png)

Excalidraw: [file](excalidraw/04-sources-observers.excalidraw), [clipboard](excalidraw/04-sources-observers.clipboard.json)

### 5. Every heat path

Read down a column for where one source's heat goes, and across a row for everything that warms one observer. Cells in series carry the same power and their temperature drops add. `τ_d` is one cell whose value depends on the source, the observer and the distance between them.

![Every heat path](figures/walk-05-heat-paths-diagram.png)

![Equations](figures/walk-05-heat-paths-math.png)

Excalidraw: [file](excalidraw/05-heat-paths.excalidraw), [clipboard](excalidraw/05-heat-paths.clipboard.json)

## Part 3: The feedback loop, and solving it

### 6. Temperature changes the heat

Follow the arrows. The heater turns voltage into heat, heat passes through the RC cells, and the drops add up to the ring temperature. A warmer heater resists more and makes less heat. A warmer ring moves its resonance, which changes the light it absorbs, which changes its temperature.

![Temperature changes the heat](figures/walk-06-feedback-loop-diagram.png)

![Equations](figures/walk-06-feedback-loop-math.png)

Excalidraw: [file](excalidraw/06-feedback-loop.excalidraw), [clipboard](excalidraw/06-feedback-loop.clipboard.json)

### 7. Heat in against heat out

Put the absorbed light into the first ODE. Heat in is the resonance peak and heat out is a straight line. The gap between them is `C dT/dt`, so the ring settles where they cross.

![Heat in against heat out](figures/walk-07-balance-plot.png)

![Equations](figures/walk-07-balance-math.png)

### 8. One, two or three crossings

The other heat slides the line sideways. It misses the peak, touches it, or cuts through it.

![One, two or three crossings](figures/walk-08-crossings-plot.png)

![Equations](figures/walk-08-crossings-math.png)

### 9. One step is the same graph

Put the absorbed light into the step formula and one unknown is left. The absorbed light is between zero and its maximum, so the answer must be inside the grey range.

![One step is the same graph](figures/walk-09-step-equation-plot.png)

![Equations](figures/walk-09-step-equation-math.png)

### 10. Newton, bounded

Plain Newton follows the tangent and can jump over the nearest crossing. The peak can only bend so sharply, so each step stops at the earliest place the mismatch could reach zero.

![Newton, bounded](figures/walk-10-newton-plot.png)

![Equations](figures/walk-10-newton-math.png)

### 11. The loop, solved every step

Find the mismatch, take the safe step, repeat until it is zero. Then update every cell and pass the light to the next ring.

![The loop, solved every step](figures/walk-11-newton-loop-diagram.png)

![Equations](figures/walk-11-newton-loop-math.png)

Excalidraw: [file](excalidraw/11-newton-loop.excalidraw), [clipboard](excalidraw/11-newton-loop.clipboard.json)

## Rebuild

Run from the repository root. The plots and equations need `tectonic` and `pdftocairo`.

```bash
.venv/bin/python docs/slides/thermal-walkthrough/curves.py
.venv/bin/python docs/slides/thermal-walkthrough/build.py
.venv/bin/python docs/slides/thermal-walkthrough/make_excalidraw.py
```
