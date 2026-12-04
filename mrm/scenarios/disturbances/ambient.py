# Set the package temperature, die heating and the thermal conditions at startup.
from __future__ import annotations

import math
from collections.abc import Sequence
from mrm.scenarios.component_inputs import validation_element_indices, validation_scenario_index
from mrm.scenarios import generators
from mrm.scenarios.published_inputs import (
    SOAK_T_LOW_C,
    SOAK_T_HIGH_C,
    SOAK_CYCLE_S,
    SOAK_N_CYCLES,
    XPU_RATE_K_PER_S_RANGE,
    XPU_T_PEAK_RATE_S,
    JUNCTION_RANGE_C,
)
from mrm.units import physics_kelvin_from_celsius


# base


# hold the base temperature constant.
# use the default 25 degC if no value is supplied.
def assembly_static(
    *,
    ambient_c: float | None = None,  # ambient_c = T (degC) - constant package temperature at the start of the run - type float | None
) -> (
    generators.Scenario  # return = scenario (K) - device held at its configured or supplied package temperature - type generators.Scenario
):
    # An omitted ambient inherits the preset. A supplied value is an absolute Celsius temperature.
    defaults = {} if ambient_c is None else {"thermal.t_base_k": physics_kelvin_from_celsius(float(ambient_c))}
    return generators.Scenario(name="static", defaults=defaults, description="constant ambient, no disturbance")


# base temperature (path 1) and XPU events (path 3)


# cycle the package base temperature for the read-off endurance test.
# defaults give 90 triangular cycles from 33 to 108 degC, each 20.3 minutes.
# the rate is about 0.123 K/s and total duration is 30.45 hours.
# hold the final temperature after the last cycle.
# these are read-offs of one experiment.
# time compression speeds up this slow signal.
# the load-time rule keeps its rate below one percent of the fast transient rate, limiting compression to about 170.
# report a compressed result only after the one-cycle convergence comparison at factors 1, 10, and 100 passes.
def assembly_soak(
    *,
    t_low_c: float = SOAK_T_LOW_C,  # t_low_c = low (degC) - lower temperature of the requested excursion - type float scalar
    t_high_c: float = SOAK_T_HIGH_C,  # t_high_c = high (degC) - upper temperature of the requested excursion - type float scalar
    cycle_s: float = SOAK_CYCLE_S,  # cycle_s = period (s) - duration of a complete heating and cooling cycle - type float scalar
    n_cycles: int = SOAK_N_CYCLES,  # n_cycles = count (1) - number of complete temperature cycles in the physical scenario - type int scalar
    start: str = 'low',  # start = initial (1) - begin the cycle at its low or high temperature - type str scalar
    time_compression: float = 1.0,  # time_compression = factor (1) - ratio of physical disturbance time to simulated time for slow components - type float scalar
    compressible: bool = True,  # compressible = slow (1) - allow experiment time compression to accelerate this input - type bool scalar
) -> (
    generators.Scenario  # return = scenario (K) - package temperature cycling between the requested endpoints - type generators.Scenario
):
    # The chosen endpoint fixes the phase of the first thermal cycle.
    if start not in ("low", "high"):
        # Other words leave the initial temperature undefined.
        raise generators.ScenarioError("start must be low or high")
    n_cycles = validation_scenario_index(n_cycles, "soak cycle count")
    # The endurance run counts whole cycles of a repeating waveform.
    if n_cycles < 1 or not math.isfinite(cycle_s) or cycle_s <= 0:
        # A zero-length cycle has no ramp rate, and the run must contain at least one cycle.
        raise generators.ScenarioError("soak needs a positive number of cycles with a finite positive period")
    # A triangle reaches the opposite endpoint after half a period.
    phase = 0.0 if start == "low" else cycle_s / 2
    total = n_cycles * cycle_s
    component = generators.assembly_triangle(
        "thermal.t_base_k",
        cycle_s,
        amp=t_high_c - t_low_c,
        offset=physics_kelvin_from_celsius(float(t_low_c)),
        absolute=True,
        slow=compressible,
        phase_s=phase,
        t1_s=total,
        hold_after=True,
        label="soak",
        stream="scenario_soak",
        provenance="read-off",
        source="LM26-S",
        note="slide 10 left: 33-108 degC, ~90 cycles of ~20.3 min, ~0.124 degC/s, 30.4 h",
    )
    # The saved duration is physical time. Compression applies when the engine compiles the slow waveform.
    return generators.Scenario(
        name="soak",
        components=(component,),
        time_compression=time_compression,
        duration_s=total,
        slow_cycle_s=cycle_s,
        description=f"soak {t_low_c}-{t_high_c} degC, {n_cycles} x {cycle_s / 60:.1f} min "
        f"({(t_high_c - t_low_c) / (cycle_s / 2):.3f} degC/s)",
        provenance=(
            {
                "item": "soak",
                "value": [t_low_c, t_high_c, cycle_s, n_cycles],
                "provenance": "read-off",
                "source": "LM26-S",
                "note": "01 section 2.5, D5",
            },
        ),
    )


# add a die-wide temperature rise representing an XPU power-state change.
# the source gives peak rates from 10 to 120 K/s within about 30 ms.
# assume a raised-cosine rise of duration twice that peak-rate time.
# without `delta_k`, derive the rise from the requested rate, about 4.6 K for the defaults.
# an optional down event returns to the old state.
# add any slow package tail as a separate base-temperature profile.
# the plant adds this rise to the base.
def assembly_xpu_power_step(
    *,
    rate_k_per_s: float = XPU_RATE_K_PER_S_RANGE[1],  # rate_k_per_s = rate (K/s) - temperature ramp rate used to construct the requested trajectory - type float scalar
    t_peak_rate_s: float = XPU_T_PEAK_RATE_S,  # t_peak_rate_s = half_rise (s) - time from start to the fastest point of the raised-cosine temperature rise - type float scalar
    t0_s: float = 0.01,  # t0_s = start (s) - time on the experiment clock when the disturbance begins - type float scalar
    delta_k: float | None = None,  # delta_k = rise (K) - total temperature increase or None to infer it from the peak rate - type float | None
    t_down_s: float | None = None,  # t_down_s = down (s) - optional time at which the die starts returning to its previous temperature - type float | None
) -> (
    generators.Scenario  # return = scenario (K) - transient die temperature rise added to the package base - type generators.Scenario
):
    # The assumed rise takes twice the time from onset to maximum slope.
    if not math.isfinite(t_peak_rate_s) or t_peak_rate_s <= 0:
        # A zero or infinite rise time cannot produce a finite peak rate for this step.
        raise generators.ScenarioError("XPU peak rate time must be finite and positive")
    rise_duration_s = 2.0 * t_peak_rate_s  # duration of the rise, s
    # The maximum slope of a raised cosine is pi times its height divided by twice its duration. Invert that relation when only the rate is supplied.
    rise_k = 2.0 * rise_duration_s * rate_k_per_s / math.pi if delta_k is None else float(delta_k)
    components = [
        generators.assembly_smooth_step(
            "thermal.xpu_rise_k",
            t0_s,
            rise_duration_s,
            amp=rise_k,
            label="xpu_up",
            stream="scenario_xpu",
            provenance="printed",
            source="textbook-REF",
            note=f"[MRVL] {rate_k_per_s} degC/s within ~{t_peak_rate_s * 1e3:.0f} ms "
            f"(secondary); raised-cosine shape assumed",
        )
    ]
    # An omitted down event leaves the die at its new temperature.
    if t_down_s is not None:
        # The down transition models a return from the fully established hot state.
        if t_down_s < t0_s + rise_duration_s:
            # Overlapping opposite ramps would change the requested peak temperature.
            raise generators.ScenarioError("t_down_s must come after the rise has finished")
        components.append(
            generators.assembly_smooth_step(
                "thermal.xpu_rise_k",
                t_down_s,
                rise_duration_s,
                amp=-rise_k,
                label="xpu_down",
                stream="scenario_xpu",
                provenance="assumed",
                note="return to the old state",
            )
        )
    # Report the actual peak rate of this profile, which can differ from the input rate when the author supplies its height.
    return generators.Scenario(
        name="xpu_power_step",
        components=tuple(components),
        description=f"XPU power step: {rise_k:.3g} K at peak {math.pi * rise_k / (2 * rise_duration_s):.4g} degC/s",
    )


# start-up (cold and warm start)


# [cold start] Cold start in an unknown thermal environment — heaters at zero and no stored calibration (the factory calibration table is withheld from the controller).
# the ambient is anywhere in 0-105 degC (the printed closed-loop range, LM26-S slide 9. textbook cold start), drawn uniformly per world from the counter RNG.
# the laser static error (+-20 GHz) and the per-ring offsets come from the config (realize).
# `laser_turn_on_s` > 0 ramps the lines on from zero (assumed).
def assembly_cold_start(
    *,
    ambient_c_range: Sequence[float] = JUNCTION_RANGE_C,  # ambient_c_range = range (degC) - minimum and maximum possible package temperatures at startup - type Sequence[float]
    laser_turn_on_s: float = 0.0,  # laser_turn_on_s = ramp (s) - time for selected lines to reach normal power after startup - type float scalar
    lines: int | Sequence[int] | None = None,  # lines = selection (1) - indices of affected laser lines or None for all lines - type int | Sequence[int] | None
) -> (
    generators.Scenario  # return = scenario (mixed units) - cold device start with a sampled ambient and optional laser turn-on - type generators.Scenario
):
    # Each world draws one ambient uniformly between a lower and an upper bound.
    if len(ambient_c_range) != 2:
        # Both limits are needed to define its distribution.
        raise generators.ScenarioError("ambient_c_range needs a minimum and maximum in degrees Celsius")
    lo, hi = map(float, ambient_c_range)
    # A startup ramp measures elapsed time from power-on.
    if not math.isfinite(laser_turn_on_s) or laser_turn_on_s < 0:
        # A negative duration would silently turn the laser on immediately.
        raise generators.ScenarioError("laser turn-on duration must be finite and nonnegative")
    components = [
        generators.assembly_random_levels(
            "thermal.t_base_k",
            interval_s=math.inf,
            dist="uniform",
            a=physics_kelvin_from_celsius(float(lo)),
            b=physics_kelvin_from_celsius(float(hi)),
            absolute=True,
            label="cold_ambient",
            stream="scenario_cold_start",
            provenance="printed",
            source="LM26-S",
            note="ambient uniform over 0-105 degC",
        )
    ]
    # A duration of zero starts with the normal optical power. A positive duration raises it gradually.
    if laser_turn_on_s > 0:
        components.append(
            generators.assembly_linear_table(
                "laser.line_enable",
                [0.0, laser_turn_on_s],
                [0.0, 1.0],
                absolute=True,
                elements=validation_element_indices(lines),
                label="laser_turn_on",
                stream="scenario_cold_start",
                provenance="assumed",
                note="laser turn-on ramp",
            )
        )
    return generators.Scenario(
        name="cold_start",
        components=tuple(components),
        reset=generators.ResetSpec(
            start="cold",
            heater_init="zero",
            factory_cal=False,
            note="textbook B5: heaters at zero, no stored calibration",
        ),
        description=f"cold start, ambient uniform {lo}-{hi} degC",
    )


# start from factory heater settings and give the controller its calibration table.
# use the supplied ambient as a default that a stacked temperature profile can replace.
# the default 25 degC is assumed because the factory temperature is not published.
def assembly_warm_start(
    *,
    ambient_c: float = 25.0,  # ambient_c = T (degC) - constant package temperature at the start of the run - type float scalar
) -> (
    generators.Scenario  # return = scenario (K) - factory startup request with a default ambient temperature - type generators.Scenario
):
    # a stacked soak or ambient profile replaces this default.
    return generators.Scenario(
        name="warm_start",
        defaults={"thermal.t_base_k": physics_kelvin_from_celsius(float(ambient_c))},
        reset=generators.ResetSpec(start="warm", heater_init="factory", factory_cal=True),
        description=f"warm start at {ambient_c} degC",
        provenance=(
            {
                "item": "warm-start ambient",
                "value": ambient_c,
                "provenance": "assumed",
                "source": "",
                "note": "factory-calibration temperature not published",
            },
        ),
    )
