# Change the modulator bias or measure its operating range as temperature varies.
from __future__ import annotations

import math
from collections.abc import Sequence
from mrm.scenarios.component_inputs import validation_element_indices
from mrm.scenarios import generators
from mrm.scenarios.published_inputs import (
    JUNCTION_RANGE_C,
)
from mrm.units import physics_kelvin_from_celsius
from mrm.scenarios.disturbances.schedule import assembly_event_schedule


# bias (an offset is always allowed - an absolute bias only when the scenario owns it)


# supply ripple on the modulator bias — a sine on `tx.bias_offset_v` (additive).
# There is no public number — 5 mV at 100 kHz is assumed (a switching-regulator residue. at about 50 pm/V it moves the resonance by about 0.25 pm).
# 100 kHz keeps 10 samples per period at the 1 us tick.
def assembly_bias_ripple(
    *,
    amplitude_v: float = 0.005,  # amplitude_v = amplitude (V) - peak AC voltage added to modulator bias - type float scalar
    freq_hz: float = 100000.0,  # freq_hz = frequency (Hz) - number of bias ripple cycles per second - type float scalar
    rings: int | Sequence[int] | None = None,  # rings = selection (1) - indices of affected rings or None for all rings - type int | Sequence[int] | None
    phase_s: float = 0.0,  # phase_s = phase (s) - time offset into the chosen periodic disturbance - type float scalar
    t0_s: float = 0.0,  # t0_s = start (s) - time on the experiment clock when the disturbance begins - type float scalar
) -> (
    generators.Scenario  # return = scenario (V) - sinusoidal addition to the ordinary modulator bias - type generators.Scenario
):
    # The waveform generator takes the period in seconds.
    if not math.isfinite(freq_hz) or freq_hz <= 0:
        # The reciprocal of zero or an infinite frequency cannot describe a finite cycle.
        raise generators.ScenarioError("bias ripple frequency must be finite and positive")
    # One cycle lasts one over the frequency. The resulting voltage adds to the existing bias command.
    component = generators.assembly_sine(
        "tx.bias_offset_v",
        1.0 / freq_hz,
        amp=amplitude_v,
        elements=validation_element_indices(rings),
        phase_s=phase_s,
        t0_s=t0_s,
        label="bias_ripple",
        stream="scenario_bias",
        provenance="assumed",
        source="",
        note="supply ripple (assumed size and frequency)",
    )
    return generators.Scenario(
        name="bias_ripple", components=(component,), description=f"bias ripple {amplitude_v} V at {freq_hz} Hz"
    )


# a bias droop or step of `delta_v` (V) at t_s (s) on `tx.bias_offset_v` (additive. the size is assumed).
def assembly_bias_step(
    *,
    t_s: float = 0.01,  # t_s = time (s) - instant of the requested change - type float scalar
    delta_v: float = -0.05,  # delta_v = offset (V) - voltage added to the ordinary modulator bias after the event - type float scalar
    rings: int | Sequence[int] | None = None,  # rings = selection (1) - indices of affected rings or None for all rings - type int | Sequence[int] | None
) -> (
    generators.Scenario  # return = scenario (V) - persistent shift of the modulator bias after a specified instant - type generators.Scenario
):
    component = generators.assembly_step(
        "tx.bias_offset_v",
        t_s,
        delta_v,
        elements=validation_element_indices(rings),
        label="bias_step",
        stream="scenario_bias",
        provenance="assumed",
        note="bias droop (assumed)",
    )
    return generators.Scenario(
        name="bias_step", components=(component,), description=f"bias step {delta_v} V at {t_s} s"
    )


# [optical contrast map] The relOMA plane — the base temperature is swept 0 -> 105 degC (the printed closed-loop range, LM26-S slide 9) at each bias of the printed 1.0-3.75 V axis, with the loop closed.
# the scenario OWNS tx.bias here (controller_interface.bind.tx.bias — scenario).
# each bias holds for one monotonic sweep of `sweep_s` (assumed) — up for even and down for odd bias indices, so the temperature is continuous (a 105 K jump between biases would unlock the loop).
# static locked maps are better done with the experiment kind locked_steady_state.
def assembly_reloma_plane(
    *,
    biases_v: Sequence[float] = (1.0, 1.5, 2.0, 2.25, 2.5, 3.0, 3.5, 3.75),  # biases_v = levels (V) - successive absolute bias commands during the temperature sweeps - type Sequence[float]
    t_low_c: float = JUNCTION_RANGE_C[0],  # t_low_c = low (degC) - lower temperature of the requested excursion - type float scalar
    t_high_c: float = JUNCTION_RANGE_C[1],  # t_high_c = high (degC) - upper temperature of the requested excursion - type float scalar
    sweep_s: float = 10.0,  # sweep_s = duration (s) - duration of one temperature sweep at a fixed bias - type float scalar
) -> (
    generators.Scenario  # return = scenario (V and K) - synchronized absolute bias and package-temperature sweep for the modulation map - type generators.Scenario
):
    n_biases = len(biases_v)
    # The temperature sweeps once at each listed voltage.
    if not n_biases or not math.isfinite(sweep_s) or sweep_s <= 0:
        # With no voltages or no time for a sweep there would be no operating points to measure.
        raise generators.ScenarioError("the bias plane needs at least one voltage and a finite positive sweep time")
    # a triangle (up for bias 0, down for bias 1, ...), so the base temperature never jumps by 105 K between biases
    base_temp = generators.assembly_triangle(
        "thermal.t_base_k",
        2.0 * sweep_s,
        amp=t_high_c - t_low_c,
        offset=physics_kelvin_from_celsius(float(t_low_c)),
        absolute=True,
        t1_s=n_biases * sweep_s,
        hold_after=True,
        label="reloma_temperature",
        stream="scenario_reloma",
        provenance="printed",
        source="LM26-S",
        note="0-105 degC closed-loop junction range",
    )
    edges = [i * sweep_s for i in range(1, n_biases)]
    bias = assembly_event_schedule(
        "tx.bias_v",
        edges,
        list(biases_v),
        label="reloma_bias",
        stream="scenario_reloma",
        provenance="printed",
        source="LM26-S",
        note="LIGHTMATTER_2026 bias axis 1.0-3.75 V",
    )
    return generators.Scenario(
        name="reloma_plane",
        components=(base_temp, bias),
        duration_s=n_biases * sweep_s,
        description=f"relOMA plane over {list(biases_v)} V x {t_low_c}-{t_high_c} degC",
    )
