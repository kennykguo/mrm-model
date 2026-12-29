# Set the power of a nearby heater or calibrate it to a measured disturbance at a victim ring.
from __future__ import annotations

import inspect
import math
from collections.abc import Callable, Mapping
from typing import Any
from mrm.scenarios import generators
from mrm.scenarios.calibrate import LM_DLAMBDA_DT_M_PER_K, AggressorTarget
from mrm.scenarios.published_inputs import (
    AGGRESSOR_PD_ADJACENT_SITE,
    HEATER_CYCLE_PEAK_C,
    HEATER_CYCLE_SWING_K,
    HEATER_CYCLE_PERIOD_S,
    HEATER_CYCLE_BASE_C,
    HEATER_RAMP_RATE_K_PER_S,
    HEATER_RAMP_LOW_C,
    HEATER_RAMP_HIGH_C,
    HEATER_RAMP_PERIOD_S,
)
from mrm.units import physics_kelvin_from_celsius


# on-die aggressors (path 2 - heater power into the ROM)


# build the nearby heater cycle slide-10 rectified-sine aggressor target at the victim ring.
# the corrected read-off fit is `113.6 - 88.5*abs(sin(pi*t/0.1307))` degC.
# it ranges from 25.1 to 113.6 degC, with peak rate 2127 K/s and mean absolute rate 1354 K/s.
# the fit error is 0.34 degC RMS.
# the older parabolic reading fits five times worse and would imply a 2780 K/s peak.
# CAL-13a checks the fit.
# resonance referencing interprets the plotted temperature through the published 15 GHz/K conversion, about 85.86 pm/K at 1310 nm.
# temperature referencing uses the ring rise, corrected by `thermometer_fraction` for a remote sensor.
# the symmetric-triangle alternative keeps the swing and period.
# calibration later finds nonnegative heater power at `site` that produces the target through the thermal model.
# this also heats neighboring observers.
# the scenario cannot compile before calibration.
# `set_base` supplies the assumed aggressor-off temperature as a default.
# a stacked base profile replaces it.
def assembly_nearby_heater_cycle(
    *,
    site: str = 'aggressor',  # site = location (1) - layout name of the heater injecting power into the die - type str scalar
    victim_ring: int = 0,  # victim_ring = ring (1) - zero-based ring whose thermal response calibrates the heater power - type int scalar
    referencing: str = 'resonance',  # referencing = reference (1) - interpret the published trajectory as resonance motion or thermometer temperature - type str scalar
    waveform: str = 'rectified_sine',  # waveform = shape (1) - time profile of the requested disturbance - type str scalar
    t_max_c: float = HEATER_CYCLE_PEAK_C,  # t_max_c = peak (degC) - highest plotted temperature in the nearby heater cycle cycle - type float scalar
    delta_t_k: float = HEATER_CYCLE_SWING_K,  # delta_t_k = swing (K) - temperature drop from the peak to the trough - type float scalar
    period_s: float = HEATER_CYCLE_PERIOD_S,  # period_s = period (s) - duration of a full disturbance cycle - type float scalar
    t_base_c: float = HEATER_CYCLE_BASE_C,  # t_base_c = base (degC) - package temperature with the local heater off - type float scalar
    phase_s: float = 0.0,  # phase_s = phase (s) - time offset into the chosen periodic disturbance - type float scalar
    thermometer_fraction: float = 1.0,  # thermometer_fraction = fraction (1) - readout temperature rise divided by the ring temperature rise - type float scalar
    dlambda_dt_ref_pm_per_k: float | None = None,  # dlambda_dt_ref_pm_per_k = slope (pm/K) - published temperature-to-wavelength conversion used when interpreting the target - type float | None
    set_base: bool = True,  # set_base = set_base (1) - supply the heater-off package temperature as a scenario default - type bool scalar
) -> (
    generators.Scenario  # return = scenario (K) - slide-10 disturbance awaiting calibration to a heater power waveform - type generators.Scenario
):
    # The nearby heater cycle evidence supplies a fitted rectified sine and a separate equal-swing triangle study.
    if waveform not in ("rectified_sine", "symmetric_triangle"):
        # An unknown waveform would make the heater calibration solve a different physical experiment.
        raise generators.ScenarioError(f"nearby heater cycle waveform must be rectified_sine or symmetric_triangle, got {waveform!r}")
    # The published 15 GHz/K slope is converted at 1310 nm. A scenario may supply its own slope in pm/K.
    if dlambda_dt_ref_pm_per_k is None:
        reference_slope_m_per_k = LM_DLAMBDA_DT_M_PER_K
        slope_source, slope_provenance = "LM26-P", "printed"
    else:
        # One picometre is 1e-12 m. Record that the experiment supplied this value.
        reference_slope_m_per_k = dlambda_dt_ref_pm_per_k * 1e-12
        slope_source, slope_provenance = "scenario input", "assumed"
    # The measured fit error belongs to the published rectified sine at its original amplitude and period.
    if (waveform == "rectified_sine" and t_max_c == HEATER_CYCLE_PEAK_C and
            delta_t_k == HEATER_CYCLE_SWING_K and period_s == HEATER_CYCLE_PERIOD_S):
        curve_source, provenance = "LM26-S", "read-off"
        curve_note = "slide 10 temperature panel; rectified-sine fit 0.34 degC rms (01 verification log item 5)"
    else:
        # A new shape, temperature range or period is an experimental assumption.
        curve_source, provenance = "scenario input", "assumed"
        curve_note = "scenario waveform and parameters selected for comparison with the slide-10 fit"
    common = dict(
        provenance=provenance,
        source=curve_source,
        note=curve_note,
        units=referencing,
        period_s=float(period_s),
        t_base_k=physics_kelvin_from_celsius(float(t_base_c)),
        delta_k=float(delta_t_k),
        s_ref_m_per_k=reference_slope_m_per_k,
        thermometer_fraction=thermometer_fraction,
        name="A1 slide-10 aggressor",
    )
    # The fitted sine is anchored at the observed peak temperature and falls over the first half-cycle.
    if waveform == "rectified_sine":
        target = AggressorTarget(
            form="rectified_sine",
            t_max_k=physics_kelvin_from_celsius(float(t_max_c)),
            phase_s=float(phase_s),
            **common,
        )
    else:
        # start the triangle at its maximum to match the rectified-sine phase.
        target = AggressorTarget(
            form="trapezoid",
            t_low_k=physics_kelvin_from_celsius(float(t_max_c - delta_t_k)),
            rise_s=period_s / 2,
            high_s=0.0,
            fall_s=period_s / 2,
            phase_s=float(phase_s) + period_s / 2,
            **common,
        )
    # a base-temperature profile replaces this default when scenarios are stacked.
    # scenario.ambient_c can also override it.
    defaults = {"thermal.t_base_k": physics_kelvin_from_celsius(float(t_base_c))} if set_base else {}
    return generators.Scenario(
        name="nearby_heater_cycle",
        defaults=defaults,
        aggressors=(
            generators.AggressorSpec(
                site=site,
                victim_ring=victim_ring,
                target=target,
                note="power calibrated so that the victim ring follows the target",
            ),
        ),
        description=(f"nearby heater cycle target at ring {victim_ring} ({referencing} referencing). "
                     f"{waveform.replace('_', ' ')} from {t_max_c - delta_t_k:g} to {t_max_c:g} degC, "
                     f"period {period_s:g} s, time offset {phase_s:g} s."),
        provenance=(
            {
                "item": "nearby heater cycle trajectory",
                "value": [t_max_c, delta_t_k, period_s],
                "provenance": provenance,
                "source": curve_source,
                "note": curve_note,
            },
            {
                "item": "reference wavelength shift per kelvin (m/K)",
                "value": reference_slope_m_per_k,
                "provenance": slope_provenance,
                "source": slope_source,
                "note": "the published 15 GHz/K gives the default slope at 1310 nm",
            },
            {
                "item": "nearby heater cycle base temperature",
                "value": t_base_c,
                "provenance": "assumed",
                "source": "LM26-P",
                "note": "assumed package temperature with the local heater off",
            },
        ),
    )


# build periodic heater ramp from the paper's stated 808 K/s, temperature range, and period.
# the paper does not resolve the waveform.
# `reading` selects an interpretation.
# the default symmetric triangle takes 808 as swing per 100 ms, giving 80.8 K and edges of 1616 K/s.
# the rectified sine keeps that swing and period, with a 2538 K/s peak.
# both run from 25 to 105.8 degC with the default values.
# the one-sided sawtooth takes 808 K/s as the actual rise slope.
# an 80 K rise takes 99 ms, leaving about 1 ms to cool.
# calibration exposes the large return error because a heater cannot remove heat that fast.
# `ramp_per_period` uses 808 K/s for both ramps, making a 200 ms cycle with an 80.8 K swing.
# the thermal notes favor that interpretation from the arithmetic.
# these are hypotheses.
# apply the same target referencing and power calibration as nearby heater cycle.
# CAL-13b checks the stated rate.
# the published run may use the same heater as nearby heater cycle.
def assembly_periodic_heater_ramp(
    *,
    site: str = 'aggressor',  # site = location (1) - layout name of the heater injecting power into the die - type str scalar
    victim_ring: int = 0,  # victim_ring = ring (1) - zero-based ring whose thermal response calibrates the heater power - type int scalar
    referencing: str = 'resonance',  # referencing = reference (1) - interpret the published trajectory as resonance motion or thermometer temperature - type str scalar
    reading: str = 'symmetric_triangle',  # reading = interpretation (1) - assumed waveform consistent with the incomplete periodic heater ramp temperature record - type str scalar
    rate_k_per_s: float = HEATER_RAMP_RATE_K_PER_S,  # rate_k_per_s = rate (K/s) - temperature ramp rate used to construct the requested trajectory - type float scalar
    t_low_c: float = HEATER_RAMP_LOW_C,  # t_low_c = low (degC) - lower temperature of the requested excursion - type float scalar
    t_high_c: float | None = None,  # t_high_c = high (degC) - upper temperature of the requested excursion - type float | None
    period_s: float = HEATER_RAMP_PERIOD_S,  # period_s = period (s) - duration of a full disturbance cycle - type float scalar
    t_base_c: float | None = None,  # t_base_c = base (degC) - package temperature with the local heater off - type float | None
    thermometer_fraction: float = 1.0,  # thermometer_fraction = fraction (1) - readout temperature rise divided by the ring temperature rise - type float scalar
    dlambda_dt_ref_pm_per_k: float | None = None,  # dlambda_dt_ref_pm_per_k = slope (pm/K) - published temperature-to-wavelength conversion used when interpreting the target - type float | None
    set_base: bool = True,  # set_base = set_base (1) - supply the heater-off package temperature as a scenario default - type bool scalar
) -> (
    generators.Scenario  # return = scenario (K) - selected interpretation of the published periodic heater ramp temperature excursion - type generators.Scenario
):
    # periodic heater ramp has several interpretations because the paper gives a rate, range and period without a recorded waveform.
    if reading not in ("symmetric_triangle", "rectified_sine", "one_sided_sawtooth", "ramp_per_period"):
        # Each supported reading defines the heating and cooling times used in the power fit.
        raise generators.ScenarioError(f"unknown periodic heater ramp reading {reading!r}")
    # Use the published resonance conversion unless an experiment supplies its own slope. One picometre is 1e-12 metres.
    reference_slope_m_per_k = (
        LM_DLAMBDA_DT_M_PER_K if dlambda_dt_ref_pm_per_k is None else dlambda_dt_ref_pm_per_k * 1e-12
    )
    # The heating leg uses the stated rate to infer either its duration or its temperature change.
    if not math.isfinite(rate_k_per_s) or rate_k_per_s <= 0:
        # A nonpositive or infinite rise rate cannot reach the upper temperature on a physical ramp.
        raise generators.ScenarioError("periodic heater ramp rise rate must be finite and positive")
    base_c = t_low_c if t_base_c is None else t_base_c  # base temperature, degC
    # The sawtooth interpretation uses the printed rate throughout a single rising edge.
    if reading == "one_sided_sawtooth":
        # A supplied peak overrides the approximate 105 degree endpoint reported for this reading.
        high_c = HEATER_RAMP_HIGH_C if t_high_c is None else t_high_c
        # Temperature differences have the same size in kelvin and Celsius. Dividing the swing by the rate gives seconds.
        swing_k = high_c - t_low_c
        rise_s = swing_k / rate_k_per_s
        # The cycle needs time to return to its starting temperature after heating.
        if rise_s >= period_s:
            # A rise consuming the whole period leaves no finite cooling interval.
            raise generators.ScenarioError(
                f"one-sided sawtooth: a {swing_k} K ramp at {rate_k_per_s} K/s does not fit in {period_s} s"
            )
        # The time left after the rise becomes the return leg of the sawtooth.
        shape = dict(
            form="trapezoid",
            t_low_k=physics_kelvin_from_celsius(float(t_low_c)),
            rise_s=rise_s,
            high_s=0.0,
            fall_s=period_s - rise_s,
        )
    # The ramp-per-period reading takes the stated 100 ms as the duration of one edge.
    elif reading == "ramp_per_period":
        # Without a stated upper endpoint, rate times edge duration determines the swing.
        swing_k = rate_k_per_s * period_s if t_high_c is None else t_high_c - t_low_c
        ramp_s = swing_k / rate_k_per_s  # = period_s for the printed numbers
        shape = dict(
            form="trapezoid",
            t_low_k=physics_kelvin_from_celsius(float(t_low_c)),
            rise_s=ramp_s,
            high_s=0.0,
            fall_s=ramp_s,
        )
        period_s = 2.0 * ramp_s  # the cycle is two ramps
    else:
        # For both symmetric readings, the quoted period sets the swing when no upper temperature was supplied.
        swing_k = rate_k_per_s * period_s if t_high_c is None else t_high_c - t_low_c
        # A triangle spends equal time heating and cooling.
        if reading == "symmetric_triangle":
            # With zero hold time each linear edge occupies half the full cycle.
            shape = dict(
                form="trapezoid",
                t_low_k=physics_kelvin_from_celsius(float(t_low_c)),
                rise_s=period_s / 2,
                high_s=0.0,
                fall_s=period_s / 2,
            )
        else:
            # A rectified sine falls from its peak, so add the full swing to the supplied trough.
            shape = dict(form="rectified_sine", t_max_k=physics_kelvin_from_celsius(float(t_low_c + swing_k)))
    target = AggressorTarget(
        units=referencing,
        period_s=float(period_s),
        t_base_k=physics_kelvin_from_celsius(float(base_c)),
        delta_k=float(swing_k),
        s_ref_m_per_k=reference_slope_m_per_k,
        thermometer_fraction=thermometer_fraction,
        name=f"A2 808 degC/s ({reading})",
        provenance="printed",
        source="LM26-P",
        note="section 3.2; waveform not published, reading is a hypothesis (01 D7)",
        **shape,
    )
    defaults = (
        {"thermal.t_base_k": physics_kelvin_from_celsius(float(base_c))} if set_base else {}
    )  # a default - stacks with soak / cold start
    return generators.Scenario(
        name="periodic_heater_ramp",
        defaults=defaults,
        aggressors=(generators.AggressorSpec(site=site, victim_ring=victim_ring, target=target),),
        description=f"periodic heater ramp 808 degC/s aggressor, reading {reading}, dT {swing_k:.4g} K, period {period_s} s",
        provenance=(
            {
                "item": "periodic heater ramp",
                "value": [rate_k_per_s, t_low_c, period_s],
                "provenance": "printed",
                "source": "LM26-P",
                "note": f"reading {reading} (hypothesis)",
            },
        ),
    )


# Provenance note of the two *_pd_adjacent stress scenarios (also appended to their description).
_PD_ADJACENT_NOTE = (
    "STRESS test of monitor dark-current runaway, not a realistic layout: the aggressor at the layout "
    f"site {AGGRESSOR_PD_ADJACENT_SITE!r} (lightmatter_2026_eight_ring_transmitter: (0, 30) um, 5 um from ring 0's monitor PD, the former "
    "default). Every ring sees the same aggressor as in the default scenario (same ring-to-site "
    "distances, same calibrated power); only the monitor-PD paths differ (the die sensor's too under "
    "the FEM ROM, by ~2 %): the calibrated power heats ring 0's PD to hundreds of degC and its "
    "Arrhenius dark current drags every monitor lock"
)


# build the nearby heater cycle monitor-heating stress case with a fixed aggressor site.
# accept nearby heater cycle options except `site`.
# the lightmatter_2026_eight_ring_transmitter stress site is at (0, 30) um, 5 um from ring 0's photodiode.
# it is not a realistic layout.
# calibrated power can heat that observer above 600 degC in the interim model and drive large dark current.
# ring-to-source distances and calibrated ring heating match the default nearby heater cycle site.
# only the photodiode paths differ in that interim comparison.
def assembly_monitor_heater_cycle(
    **kw: Any,  # kw = options (parameter units) - disturbance options forwarded to the original heater target - type Any
) -> (
    generators.Scenario  # return = scenario (K) - nearby heater cycle target placed beside the monitor photodiode for a thermal stress study - type generators.Scenario
):
    # This stress test fixes the heater beside the monitor diode.
    if "site" in kw:
        # Use the ordinary nearby heater cycle builder to place the heater elsewhere.
        raise generators.ScenarioError(
            "monitor_heater_cycle fixes the site; use nearby_heater_cycle(site=...)"
        )
    scenario = assembly_nearby_heater_cycle(site=AGGRESSOR_PD_ADJACENT_SITE, **kw)
    # Keep the original nearby heater cycle calibration target and add the assumed site to the saved evidence.
    return scenario.assembly_scenario_variant(
        name="monitor_heater_cycle",
        description=f"{scenario.description} at site {AGGRESSOR_PD_ADJACENT_SITE} [{_PD_ADJACENT_NOTE}]",
        provenance=scenario.provenance
        + (
            {
                "item": "aggressor site",
                "value": AGGRESSOR_PD_ADJACENT_SITE,
                "provenance": "assumed",
                "source": "MODEL",
                "note": _PD_ADJACENT_NOTE,
            },
        ),
    )


# build the periodic heater ramp monitor-heating stress case at the fixed photodiode-adjacent site.
# accept periodic heater ramp options except `site`.
# use the nearby heater cycle stress layout with the periodic heater ramp target.
# in lightmatter_2026_eight_ring_transmitter, the symmetric-triangle case takes PD0 above 300 degC after about 25 ms.
# this tests dark-current sensitivity and does not represent a realistic layout.
def assembly_monitor_heater_ramp(
    **kw: Any,  # kw = options (parameter units) - disturbance options forwarded to the original heater target - type Any
) -> (
    generators.Scenario  # return = scenario (K) - periodic heater ramp target placed beside the monitor photodiode for a thermal stress study - type generators.Scenario
):
    # This stress test changes the heater site while preserving the periodic heater ramp temperature target.
    if "site" in kw:
        # A selectable site belongs to the ordinary periodic heater ramp experiment.
        raise generators.ScenarioError("monitor_heater_ramp fixes the site; use periodic_heater_ramp(site=...)")
    scenario = assembly_periodic_heater_ramp(site=AGGRESSOR_PD_ADJACENT_SITE, **kw)
    # Record the assumed layout so the extreme monitor temperature can be traced to its physical cause.
    return scenario.assembly_scenario_variant(
        name="monitor_heater_ramp",
        description=f"{scenario.description} at site {AGGRESSOR_PD_ADJACENT_SITE} [{_PD_ADJACENT_NOTE}]",
        provenance=scenario.provenance
        + (
            {
                "item": "aggressor site",
                "value": AGGRESSOR_PD_ADJACENT_SITE,
                "provenance": "assumed",
                "source": "MODEL",
                "note": _PD_ADJACENT_NOTE,
            },
        ),
    )


# give the stress builder the base builder's signature minus `site` (the scenario registry checks YAML parameters against it).
def _assembly_fixed_site_signature(
    fn: Callable[..., generators.Scenario],  # fn = stress_builder (1) - builder whose layout fixes the heater site - type Callable[..., generators.Scenario]
    base: Callable[..., generators.Scenario],  # base = target_builder (1) - corresponding heater builder with user-selectable site - type Callable[..., generators.Scenario]
) -> (
    None  # return = None - expose exactly the options an author can supply to this fixed-site stress case - type None
):
    signature = inspect.signature(base)
    fn.__signature__ = signature.replace(parameters=[p for p in signature.parameters.values() if p.name != "site"])


_assembly_fixed_site_signature(assembly_monitor_heater_cycle, assembly_nearby_heater_cycle)
_assembly_fixed_site_signature(assembly_monitor_heater_ramp, assembly_periodic_heater_ramp)


# drive a named aggressor site with a stated power waveform in W.
# accept square, sawtooth, burst, triangle, rectified-sine, or constant power.
# period, phase, and burst durations are in seconds.
# power is a user choice and needs no target calibration.
# reject the obsolete parabolic option because the slide-10 fit describes temperature.
# use nearby heater cycle to reproduce that target.
def assembly_aggressor_direct(
    *,
    site: str = 'aggressor',  # site = location (1) - layout name of the heater injecting power into the die - type str scalar
    waveform: str = 'square',  # waveform = shape (1) - time profile of the requested disturbance - type str scalar
    power_w: float = 0.1,  # power_w = power (W) - peak power delivered to the local heater - type float scalar
    period_s: float = 0.1,  # period_s = period (s) - duration of a full disturbance cycle - type float scalar
    duty: float = 0.5,  # duty = fraction (1) - fraction of the square-wave period at peak power - type float scalar
    fall_s: float = 0.0,  # fall_s = fall (s) - duration of the descending part of the sawtooth cycle - type float scalar
    phase_s: float = 0.0,  # phase_s = phase (s) - time offset into the chosen periodic disturbance - type float scalar
    burst_on_s: float = 0.0,  # burst_on_s = on_time (s) - time the heater waveform is enabled in each repeating burst - type float scalar
    burst_off_s: float = 0.0,  # burst_off_s = off_time (s) - time with the heater waveform disabled between bursts - type float scalar
    t0_s: float = 0.0,  # t0_s = start (s) - time on the experiment clock when the disturbance begins - type float scalar
    provenance: str = 'assumed',  # provenance = evidence (1) - how the scenario author obtained the selected input - type str scalar
    victim_ring: int = 0,  # victim_ring = ring (1) - zero-based ring whose thermal response calibrates the heater power - type int scalar
) -> (
    generators.Scenario  # return = scenario (W) - specified heater power waveform at a named source site - type generators.Scenario
):
    # The local heater injects energy into the die.
    if not math.isfinite(power_w) or power_w < 0:
        # Negative power would cool the die through a source calibrated only for heating.
        raise generators.ScenarioError("aggressor power must be finite and nonnegative")
    # Burst on and off times define one gate applied to the chosen power waveform.
    if not all(math.isfinite(t) and t >= 0 for t in (burst_on_s, burst_off_s)) or (burst_off_s and not burst_on_s):
        # A gap without an on interval cannot gate any heater pulse.
        raise generators.ScenarioError("burst durations must be finite and nonnegative with an on time for each gap")
    component_options = dict(
        site=site,
        phase_s=phase_s,
        t0_s=t0_s,
        label=f"aggressor_direct:{site}",
        stream="scenario_aggressor",
        provenance=provenance,
        source="",
        note=f"direct {waveform} power waveform",
    )
    # Historical fits used a parabola for the temperature curve.
    if waveform == "parabolic":
        # Applying that fit as a power waveform would confuse the observed response with the unmeasured heat input.
        raise generators.ScenarioError(
            "waveform 'parabolic' was the uncorrected slide-10 reading; the shape is a "
            "rectified sine of the TEMPERATURE (docs/research/01_LIGHTMATTER_PUBLIC.md, "
            "verification log item 5): use nearby_heater_cycle with a target, or "
            "waveform='rectified_sine' for a power waveform"
        )
    # A square power pulse switches between zero and peak power at the requested duty cycle.
    if waveform == "square":
        component = generators.assembly_square(
            "thermal.aggressor_w", period_s, duty, amp=power_w, **component_options
        )
    # A burst gates a constant heater drive over successive on and off intervals.
    elif waveform == "burst":
        # The burst needs a nonzero interval in which the heater supplies power.
        if burst_on_s <= 0:
            # With no on time this option cannot produce a burst.
            raise generators.ScenarioError("burst needs burst_on_s > 0")
        component = generators.assembly_constant("thermal.aggressor_w", power_w, **component_options)
    # A sawtooth reserves the specified fall time for its return towards zero.
    elif waveform == "sawtooth":
        component = generators.assembly_sawtooth(
            "thermal.aggressor_w", period_s, fall_s=fall_s, amp=power_w, **component_options
        )
    # A triangle has equal heating and cooling edges within each period.
    elif waveform == "triangle":
        component = generators.assembly_triangle("thermal.aggressor_w", period_s, amp=power_w, **component_options)
    # Rectifying the sine keeps the instantaneous heater drive nonnegative.
    elif waveform == "rectified_sine":
        component = generators.assembly_rectified_sine(
            "thermal.aggressor_w", period_s, amp=power_w, **component_options
        )
    # A constant source holds the peak power until a burst gate or the end of the run.
    elif waveform == "const":
        component = generators.assembly_constant("thermal.aggressor_w", power_w, **component_options)
    else:
        # Unknown shapes have no defined heater drive to compile.
        raise generators.ScenarioError(f"unknown aggressor waveform {waveform!r}")
    # Apply the optional on/off gate outside the waveform so it also works for a periodic carrier.
    if burst_on_s > 0:
        component = generators.assembly_burst(component, burst_on_s, burst_off_s)
    # Store the source of this prescribed power with the heater location for later inspection.
    record = {"provenance": provenance, "source": "", "note": f"direct power waveform {waveform}"}
    return generators.Scenario(
        name="aggressor_direct",
        aggressors=(generators.AggressorSpec(site=site, victim_ring=victim_ring, power=(component,), record=record),),
        description=f"direct aggressor power {waveform} {power_w} W at {site}",
    )


# build the local aggressor from config maps for the source and target.
# with a target, select nearby heater cycle or periodic heater ramp and defer power calibration.
# without a target, interpret the source map as a direct power waveform.
# reject source waveform options that conflict with a target that must determine that power.
def assembly_aggressor_from_config(
    aggressor: Mapping[str, Any] | None,  # aggressor = source (mixed units) - heat source description from scenario.aggressor - type Mapping[str, Any] | None
    target: Mapping[str, Any] | None,  # target = target (mixed units) - optional victim-ring temperature or resonance trajectory from scenario.target - type Mapping[str, Any] | None
) -> (
    generators.Scenario  # return = scenario (mixed units) - local heater with either stated power or an uncalibrated victim-ring target - type generators.Scenario
):
    source_options = dict(aggressor or {})
    target_options = dict(target or {})
    site = source_options.pop("site", "aggressor")
    # With no target temperature or resonance shift, the source options directly specify heater power.
    if not target_options:
        # A direct waveform has its own allowed keyword arguments.
        try:
            # Its power can be applied immediately because the user supplied the drive itself.
            return assembly_aggressor_direct(site=site, **source_options)
        except TypeError as e:
            # Identify the scenario.aggressor section when the supplied options cannot describe a direct drive.
            raise generators.ScenarioError(f"scenario.aggressor: {e}") from None
    trajectory = str(target_options.pop("trajectory", target_options.pop("name", "nearby_heater_cycle"))).lower()
    units = target_options.pop("units", "resonance")
    # The source may identify the monitored ring. Keep its index exact for validation in the heater specification.
    victim = source_options.pop("victim_ring", target_options.pop("victim_ring", 0))
    # Once a target is supplied, calibration determines the power waveform at this site.
    if source_options:
        # A simultaneous power shape would give two incompatible ways to specify the same heat input.
        raise generators.ScenarioError(
            f"scenario.aggressor keys {sorted(source_options)} conflict with scenario.target: a "
            f"target calibrates the power, so give the waveform under scenario.target"
        )
    # The first published experiment is identified by its slide-10 temperature trace.
    if trajectory in ("a1", "slide10", "a1_slide10_aggressor", "nearby_heater_cycle"):
        # Build that target at the requested site before attempting a thermal inversion.
        return assembly_nearby_heater_cycle(site=site, victim_ring=victim, referencing=units, **target_options)
    # The second experiment is identified by its reported 808 K/s ramp.
    if trajectory in ("a2", "808", "a2_808_aggressor", "periodic_heater_ramp"):
        # The chosen periodic heater ramp reading determines the waveform the heater calibration must reproduce.
        return assembly_periodic_heater_ramp(site=site, victim_ring=victim, referencing=units, **target_options)
    raise generators.ScenarioError(f"unknown target trajectory {trajectory!r}; known: nearby_heater_cycle, periodic_heater_ramp")
