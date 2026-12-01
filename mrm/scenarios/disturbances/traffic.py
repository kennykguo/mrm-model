# Describe data traffic and its electrical swing, including the pulse used in the worked experiment.
from __future__ import annotations

import math
from collections.abc import Sequence
from mrm.scenarios.component_inputs import validation_element_indices
from mrm.scenarios import generators
from mrm.scenarios.published_inputs import (
    SUN_STEP_S,
)
from mrm.scenarios.disturbances.schedule import assembly_event_schedule


# A bounded disturbance restores the old traffic state at its end. An open-ended one stays active.
def _packing_traffic_states(
    before: float,  # before = normal (signal units) - level before the window and after recovery - type float scalar
    during: float,  # during = active (signal units) - level while the disturbance is active - type float scalar
    end_s: float | None,  # end_s = end (s) - end of the window or None for a persistent change - type float | None
) -> (
    list[float]  # return = levels (signal units) - sequence of states before, during and optionally after the traffic window - type list[float]
):
    # Include a recovery state only if the traffic window has an end.
    return [before, during, before] if end_s is not None else [before, during]


# switch data traffic and its electrical heat inputs on, with an optional stop.
# off disables the driver, swing, and transitions.
# on uses nominal swing and independent bits with ones fraction p.
# their transition density is `2*p*(1-p)`, which is 0.5 for balanced scrambled traffic.
# junction and driver heating follow these changes.
def assembly_traffic_start_stop(
    *,
    t_start_s: float = 0.01,  # t_start_s = on (s) - time the transmitter begins sending traffic - type float scalar
    t_stop_s: float | None = None,  # t_stop_s = off (s) - optional time the transmitter stops sending traffic - type float | None
    rings: int | Sequence[int] | None = None,  # rings = selection (1) - indices of affected rings or None for all rings - type int | Sequence[int] | None
    ones_density: float = 0.5,  # ones_density = p (1) - probability that a transmitted bit is one while traffic is active - type float scalar
) -> (
    generators.Scenario  # return = scenario (1) - coordinated drive, swing, bit probability and transition-density changes - type generators.Scenario
):
    ones_fraction = float(ones_density)
    # The traffic probability sets how often a one is transmitted and how often independent bits differ.
    if not 0.0 <= ones_fraction <= 1.0:
        # Values outside the unit interval cannot be bit probabilities.
        raise generators.ScenarioError("ones_density must be in [0, 1]")
    # A change is either zero followed by one or one followed by zero, giving 2p(1-p) for independent bits.
    transition_density = 2.0 * ones_fraction * (1.0 - ones_fraction)
    # A supplied stop installs a second edge where the transmitter returns to its off state.
    edges = [t_start_s] + ([t_stop_s] if t_stop_s is not None else [])
    elements = validation_element_indices(rings)
    component_options = dict(
        elements=elements,
        stream="scenario_traffic",
        provenance="assumed",
        source="",
        note="traffic on/off state (07 P0-11)",
    )
    # Driver enable, swing, transition rate and bit balance change on the same clock to keep signal and heating consistent.
    components = (
        assembly_event_schedule(
            "data.driver_enable",
            edges,
            _packing_traffic_states(0.0, 1.0, t_stop_s),
            label="traffic_driver",
            **component_options,
        ),
        assembly_event_schedule(
            "data.swing_scale",
            edges,
            _packing_traffic_states(0.0, 1.0, t_stop_s),
            label="traffic_swing",
            **component_options,
        ),
        assembly_event_schedule(
            "data.transition_density",
            edges,
            _packing_traffic_states(0.0, transition_density, t_stop_s),
            label="traffic_td",
            **component_options,
        ),
        assembly_event_schedule(
            "data.ones_density",
            edges,
            _packing_traffic_states(0.5, ones_fraction, t_stop_s),
            label="traffic_ones",
            **component_options,
        ),
    )
    # Name the optional stop explicitly, including a stop at time zero.
    return generators.Scenario(
        name="traffic_start_stop",
        components=components,
        description=f"traffic on at {t_start_s} s" + (f", off at {t_stop_s} s" if t_stop_s is not None else ""),
    )


# reduce modulation swing during a window while keeping the driver enabled.
# the cited limit is at most -15 dBm OMA with mean optical power retained.
# model this as a swing factor, zero by default.
# data-derived error signals lose their modulation input.
# the additive swing change can stack with traffic start/stop, whose disabled swing is clipped back to zero.
def assembly_squelch(
    *,
    t_on_s: float = 0.01,  # t_on_s = on (s) - first instant at reduced electrical swing - type float scalar
    t_off_s: float | None = None,  # t_off_s = off (s) - first instant at restored electrical swing or None to continue - type float | None
    residual_swing: float = 0.0,  # residual_swing = fraction (1) - electrical data swing during the pulse relative to the usual swing - type float scalar
    rings: int | Sequence[int] | None = None,  # rings = selection (1) - indices of affected rings or None for all rings - type int | Sequence[int] | None
) -> (
    generators.Scenario  # return = scenario (1) - reduced electrical swing during the requested interval - type generators.Scenario
):
    # The squelch input is the fraction of normal electrical swing retained during the interruption.
    if not 0 <= residual_swing <= 1:
        # A value above one would amplify the drive and a negative swing would invert it.
        raise generators.ScenarioError("residual_swing must be a fraction in [0, 1]")
    # add residual - 1 to the nominal swing factor.
    # the lower bound clips the result to zero when traffic is already off.
    component = generators.assembly_pulse(
        "data.swing_scale",
        t_on_s,
        math.inf if t_off_s is None else t_off_s,
        float(residual_swing) - 1.0,
        elements=validation_element_indices(rings),
        label="squelch",
        stream="scenario_squelch",
        provenance="assumed",
        source="OCP",
        note="OCI specifies an optical OMA limit of -15 dBm. The electrical swing fraction is an experiment input.",
    )
    return generators.Scenario(name="squelch", components=(component,), description=f"squelch from {t_on_s} s")


# Hold the transmitter at zero or one during the idle window. The driver stays on and the bit stream has no transitions.
def assembly_idle(
    *,
    t0_s: float = 0.01,  # t0_s = start (s) - time on the experiment clock when the disturbance begins - type float scalar
    t1_s: float | None = None,  # t1_s = end (s) - optional time to restore normal scrambled traffic - type float | None
    level: float = 0.0,  # level = bit (1) - constant transmitted bit value during idle - type float scalar
    rings: int | Sequence[int] | None = None,  # rings = selection (1) - indices of affected rings or None for all rings - type int | Sequence[int] | None
) -> (
    generators.Scenario  # return = scenario (1) - driver held at a selected data level with no transitions during idle - type generators.Scenario
):
    # An idle transmitter repeatedly sends a single fixed binary value.
    if level not in (0.0, 1.0):
        # A fractional level would be a bit distribution instead of an idle word.
        raise generators.ScenarioError("idle level must be 0 or 1")
    # The optional second edge returns the link to ordinary scrambled traffic.
    edges = [t0_s] + ([t1_s] if t1_s is not None else [])
    elements = validation_element_indices(rings)
    component_options = dict(
        elements=elements, stream="scenario_idle", provenance="assumed", source="", note="idle constant level"
    )
    components = (
        assembly_event_schedule(
            "data.ones_density",
            edges,
            _packing_traffic_states(0.5, float(level), t1_s),
            label="idle_ones",
            **component_options,
        ),
        assembly_event_schedule(
            "data.transition_density",
            edges,
            _packing_traffic_states(0.5, 0.0, t1_s),
            label="idle_td",
            **component_options,
        ),
    )
    return generators.Scenario(name="idle", components=components, description=f"idle at level {level} from {t0_s} s")


# apply the statistics of a repeating bit word during a training window.
# ones density is the fraction of ones.
# transition density counts adjacent changes, including the wrap from the last bit to the first.
# the default 10 word gives 0.5 ones and one transition per bit. 1100 gives (0.5, 0.5), and 1111100000 gives (0.5, 0.2).
# these change pattern-dependent heating.
# outside the window, assume scrambled traffic with statistics (0.5, 0.5).
def assembly_training_pattern(
    *,
    bits: str = '10',  # bits = word (1) - binary word repeated cyclically during training - type str scalar
    t0_s: float = 0.01,  # t0_s = start (s) - time on the experiment clock when the disturbance begins - type float scalar
    duration_s: float | None = None,  # duration_s = duration (s) - duration of training or None to keep repeating the word - type float | None
    rings: int | Sequence[int] | None = None,  # rings = selection (1) - indices of affected rings or None for all rings - type int | Sequence[int] | None
) -> (
    generators.Scenario  # return = scenario (1) - data and transition fractions corresponding to the repeating training word - type generators.Scenario
):
    word = str(bits).strip()
    # The training sequence repeats a complete binary word.
    if not word or any(ch not in "01" for ch in word):
        # Both the bit probability and the wraparound transition count require at least one valid bit.
        raise generators.ScenarioError(f"bits must be a non-empty string of 0 and 1, got {bits!r}")
    word_length = len(word)
    # Count the ones for bit balance and all adjacent changes, including the last-to-first boundary, for transition density.
    ones_fraction = word.count("1") / word_length
    transition_density = sum(word[i] != word[(i + 1) % word_length] for i in range(word_length)) / word_length
    # A specified duration ends the pattern that many seconds after it starts.
    edges = [t0_s] + ([t0_s + duration_s] if duration_s is not None else [])

    # Keep the two computed statistics in the run record so the pattern-dependent heat can be traced to its word.
    component_options = dict(
        elements=validation_element_indices(rings),
        stream="scenario_training",
        provenance="assumed",
        source="",
        note=f"training word {word!r}: ones {ones_fraction:.4g}, transitions {transition_density:.4g} per bit (derived)",
    )
    components = (
        assembly_event_schedule(
            "data.ones_density",
            edges,
            _packing_traffic_states(0.5, ones_fraction, duration_s),
            label="training_ones",
            **component_options,
        ),
        assembly_event_schedule(
            "data.transition_density",
            edges,
            _packing_traffic_states(0.5, transition_density, duration_s),
            label="training_td",
            **component_options,
        ),
    )
    return generators.Scenario(
        name="training_pattern",
        components=components,
        description=f"training word {word!r} (ones {ones_fraction:.3g}, transitions {transition_density:.3g}) from {t0_s} s",
    )


# ones-density steps 0 -> 0.5 -> 1 every 200 ms (Sun et al., VLSI 2015 Fig. 5 — "random ones-density changed every 200 ms, including all-0 and all-1", printed. thermal notes, disturbance table, row "Data 1/0 balance changes").
# `mode='cycle'` repeats `levels` in order.
# `mode='random'` draws a level from `levels` at each step (counter RNG. `common` = the same data statistics on every ring).
# the transition density follows as 2 p (1 - p) (i.i.d. bits, derived) — 0 for all-0 and all-1.
def assembly_ones_density_steps(
    *,
    levels: Sequence[float] = (0.0, 0.5, 1.0),  # levels = fractions (1) - possible probabilities of transmitting a one - type Sequence[float]
    step_s: float = SUN_STEP_S,  # step_s = hold (s) - time before the traffic statistics change again - type float scalar
    mode: str = 'cycle',  # mode = mode (1) - schedule or stochastic process used to draw the requested physical disturbance - type str scalar
    t0_s: float = 0.0,  # t0_s = start (s) - time on the experiment clock when the disturbance begins - type float scalar
    rings: int | Sequence[int] | None = None,  # rings = selection (1) - indices of affected rings or None for all rings - type int | Sequence[int] | None
    common: bool = True,  # common = shared (1) - share the random draw across the selected elements within each world - type bool scalar
) -> (
    generators.Scenario  # return = scenario (1) - stepped bit probabilities and their matching transition densities - type generators.Scenario
):
    level_values = [float(x) for x in levels]
    # Every candidate level is a probability that the next traffic bit is one.
    if not level_values or any(not 0.0 <= x <= 1.0 for x in level_values):
        # Sampling requires a nonempty set of probabilities between zero and one.
        raise generators.ScenarioError("levels must be in [0, 1]")
    elements = validation_element_indices(rings)
    component_options = dict(
        elements=elements,
        absolute=True,
        t0_s=t0_s,
        hold_before=True,
        stream="scenario_ones_density",
        provenance="printed",
        source="SUN15",
        note="ones density steps every 200 ms (Sun et al. 2015)",
    )
    # The cycle mode visits the given probabilities in a fixed repeating order.
    if mode == "cycle":
        n = len(level_values)
        times_s = []
        ones_values = []
        # Repeat each level at both ends of its interval so linear interpolation holds it until the next switch.
        for i, x in enumerate(level_values):
            # Successive intervals meet at the same time, allowing an instantaneous level change.
            times_s += [i * step_s, (i + 1) * step_s]
            ones_values += [x, x]
        # For independent data, either 0-to-1 or 1-to-0 is a transition, with total probability 2p(1-p).
        transition_values = [2 * x * (1 - x) for x in ones_values]
        components = (
            generators.assembly_linear_table(
                "data.ones_density",
                times_s,
                ones_values,
                periodic=True,
                period_s=n * step_s,
                label="ones_cycle",
                **component_options,
            ),
            generators.assembly_linear_table(
                "data.transition_density",
                times_s,
                transition_values,
                periodic=True,
                period_s=n * step_s,
                label="td_cycle",
                **component_options,
            ),
        )
    # The random mode uses one linked draw for both the bit probability and its implied transition density.
    elif mode == "random":
        components = (
            generators.assembly_random_levels(
                "data.ones_density",
                interval_s=step_s,
                dist="choice",
                choices=level_values,
                common=common,
                link="ones_density",
                label="ones_random",
                **component_options,
            ),
            generators.assembly_random_levels(
                "data.transition_density",
                interval_s=step_s,
                dist="choice",
                choices=level_values,
                common=common,
                link="ones_density",
                map="bernoulli_td",
                label="td_random",
                **component_options,
            ),
        )
    else:
        # A level schedule requires either a defined repeating order or a source of random selections.
        raise generators.ScenarioError("mode must be cycle or random")
    return generators.Scenario(
        name="ones_density_steps",
        components=components,
        description=f"ones density {mode} over {level_values} every {step_s} s",
    )
