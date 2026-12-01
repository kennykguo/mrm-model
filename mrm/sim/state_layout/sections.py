# Names, units and event order used to describe the state of a world.
from __future__ import annotations

from dataclasses import dataclass

KINDS = {
    "state": "carried from one step to the next",
    "tick": "computed again in every step (or at every controller edge)",
    "cache": "exact speed cache (a key and its value); no effect on results",
    "counter": "counter or diagnostic for the run report",
    "ctrl_io": "controller input or output (sensor release, command registers)",
    "truth": "Truth or metric input; never reaches a controller",
    "frozen": "written once when the plant is built; the kernel only reads it",
    "unused": "in the layout, but no code reads or writes it",
}

# module aliases of `updated_by` (`controller` is the controller's own step / fast_kernel, not a module)
MODULES = {
    "absorption": "mrm.sim.tick.absorption",
    "charge": "mrm.sim.tick.charge",
    "delivery": "mrm.sim.tick.delivery",
    "drive": "mrm.sim.tick.drive",
    "endpoint": "mrm.sim.tick.endpoint",
    "heat_paths": "mrm.sim.tick.heat_paths",
    "heat_step": "mrm.sim.tick.heat_step",
    "heaters": "mrm.sim.tick.heaters",
    "inputs": "mrm.sim.tick.inputs",
    "optical_state": "mrm.sim.tick.optical_state",
    "oracle": "mrm.sim.tick.oracle",
    "self_heating": "mrm.sim.tick.self_heating",
    "sensors": "mrm.sim.tick.sensors",
    "step_length": "mrm.sim.tick.step_length",
    "timeline": "mrm.sim.tick.timeline",
    "truth": "mrm.sim.tick.truth",
    "views": "mrm.sim.tick.views",

    "kernel": "mrm.sim.kernel", "metrics": "mrm.sim.metrics", "plant": "mrm.plant.plant",
    "initial_state": "mrm.plant.bank.initial_state",
    "electrical": "mrm.plant.electrical", "phase": "mrm.plant.phase", "optics": "mrm.plant.optics",
    "datapath": "mrm.plant.datapath", "io": "mrm.plant.io", "laser": "mrm.plant.laser",
    "sensing": "mrm.plant.sensing", "thermal": "mrm.plant.thermal", "selfheat": "mrm.plant.selfheat",
    "generators": "mrm.scenarios.generators", "rng": "mrm.core.rng", "timing": "mrm.core.timing",
}


# one named stage in the event order of the compiled plant step.
@dataclass(frozen=True)
class Section:
    key: str
    title: str
    what: str


# stages follow one step from tick k to k + h.
# build and reset establish fixed parameters and initial conditions before time stepping.
SECTIONS = (
    Section("build", "Plant build", "mrm.plant.bank.engine_records.assembly_engine_records packs PlantParams into KParams and allocates KState (once per run)."),
    Section("reset", "Reset", "mrm.plant.bank.initial_state.assembly_reset_device_state (and Plant.solver_settled_thermal_state) write the initial values of a run."),
    Section("edge", "Controller edge", "At a controller edge: fast kernel, sensor release, observation packing, "
            "controller step, clip and push of the command, next edge."),
    Section("latch", "Commands latched", "Commands whose latch tick is k leave the controller pipeline and reach the "
            "DAC command inputs and the other registers."),
    Section("scenario", "Scenario", "The scenario signals at k and k + h; the controller-reset fault."),
    Section("laser", "Laser lines", "Line frequencies and powers, the turn-on ramp and the chip input loss."),
    Section("data", "Data path", "Ones density, driver enable, transition density, swing and bias offset; the bit "
            "pattern of the tick."),
    Section("fault", "Fault mask", "The fault flags of the scenario and the dac_glitch code offset."),
    Section("bias", "Bias DAC", "Latch, fast-kernel offset, latency FIFO, code transfer, noise, slew and settle."),
    Section("nrz", "NRZ levels", "The junction reverse voltage of the two NRZ levels."),
    Section("optics_in", "Optics inputs", "Ring optics at the previous ring temperature (phases, loss, coupling), "
            "the thermo-optic slope, the junction capacitance and the bounds of the self-heating solve."),
    Section("activity", "Data-activity heat", "Junction and driver heat of the data traffic."),
    Section("thermal_in", "Thermal inputs",
      "The source powers of the thermal system at the start and end of the step."),
    Section("substep", "Substep length", "The step length h (1 tick, or a power of two at the auto policy) and the "
            "values of the previous step that the auto rules compare."),
    Section("heater_split", "Heater TCR split", "The heater-resistor temperature without this step's own heater "
            "power, and the self gain."),
    Section("heater", "Heater DAC path", "Latch, fast-kernel offset, latency FIFO, glitch, code transfer, slew and "
            "settle, driver law with the heater TCR, supply limit."),
    Section("thermal", "Thermal and self-heating step", "The implicit thermal step with the self-heating solve of "
            "every ring in bus order; the optics walk runs inside it."),
    Section("sense_in", "Sensor inputs", "PD power, bus power, PD and ADC temperature, dark current, declared line, "
            "OMA and BER of the interval."),
    Section("sensors", "Sensors",
      "Monitor ADC, error counter, temperature sensors and heater readback of each tick of the step."),
    Section("truth", "Truth", "Ground truth of the state at k + h (never seen by a controller)."),
    Section("oracle", "Oracle", "The best achievable relOMA (on its period)."),
    Section("metrics", "Metrics and records", "Streaming metric accumulators and decimated records."),
    Section("bookkeeping", "Step bookkeeping", "Detuning rate of the step, step and tick counters."),
    Section("never", "No writer", "No code writes this value."),
)
SECTION_KEYS = tuple(s.key for s in SECTIONS)
