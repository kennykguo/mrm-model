# Change laser wavelength, line power or fibre loss during a run.
from __future__ import annotations

import math
from operator import itemgetter

import numpy as np
from collections.abc import Sequence
from typing import Any
from mrm.scenarios.component_inputs import validation_element_indices, validation_scenario_index
from mrm.scenarios.wavelength import physics_frequency_shift_hz
from mrm.scenarios import generators
from mrm.scenarios.calibrate import LAMBDA_REF_M
from mrm.scenarios.published_inputs import (
    _DAY_S,
    LASER_DRIFT_NM_PER_24H,
    LASER_POWER_DRIFT_PCT_PER_24H,
    SWEEP_RATE_NM_PER_S,
    SWEEP_SPAN_NM,
    SWEEP_PERIOD_S,
    REMATE_N,
    REMATE_MEAN_DB,
    REMATE_MEAN_PLUS_3SIGMA_DB,
)
from mrm.scenarios.disturbances.schedule import assembly_event_schedule


# laser (path 4 - optical only)


# build slow wavelength and power drift using the stated 24-hour limits.
# the published limits are 0.02 nm and 2.5 percent after burn-in.
# linear mode reaches those limits in one day.
# its default signs red-shift the wavelength and reduce power.
# at 1310 nm the wavelength drift is about -3.49 GHz.
# random-walk mode uses a 24-hour standard deviation of limit/3.48.
# the assumed Brownian maximum exceeds the absolute limit with probability about 1e-3.
# draw each line separately unless `common` is set.
# both modes can be compressed.
# these scenario signals add to the plant's optional drift model.
# enabling both applies both drifts.
# their random-walk assumptions differ — the plant model uses 24-hour RMS equal to limit/2.
# CAL-12 checks the published limits only.
def assembly_laser_drift(
    *,
    mode: str = 'linear',  # mode = mode (1) - schedule or stochastic process used to draw the requested physical disturbance - type str scalar
    drift_nm_per_24h: float = LASER_DRIFT_NM_PER_24H,  # drift_nm_per_24h = wavelength_change (nm) - magnitude of wavelength movement over one day - type float scalar
    power_drift_pct_per_24h: float = LASER_POWER_DRIFT_PCT_PER_24H,  # power_drift_pct_per_24h = power_change (percent) - magnitude of the change in linear optical power over one day - type float scalar
    lines: int | Sequence[int] | None = None,  # lines = selection (1) - indices of affected laser lines or None for all lines - type int | Sequence[int] | None
    common: bool = False,  # common = shared (1) - share the random draw across the selected elements within each world - type bool scalar
    wavelength_sign: float = 1.0,  # wavelength_sign = direction (1) - signed multiplier on the stated wavelength movement - type float scalar
    power_sign: float = -1.0,  # power_sign = direction (1) - signed multiplier on the stated change in optical power - type float scalar
    knot_s: float = 60.0,  # knot_s = interval (s) - elapsed physical time between successive drift samples - type float scalar
    lambda_nm: float = LAMBDA_REF_M * 1000000000.0,  # lambda_nm = reference (nm) - initial wavelength at which motion is converted to frequency - type float scalar
    compressible: bool = True,  # compressible = slow (1) - allow experiment time compression to accelerate this input - type bool scalar
    time_compression: float = 1.0,  # time_compression = factor (1) - ratio of physical disturbance time to simulated time for slow components - type float scalar
) -> (
    generators.Scenario  # return = scenario (Hz and dB) - optical frequency and power disturbances over the physical day - type generators.Scenario
):
    # The published limits give a one-day displacement. This experiment supplies the trajectory between endpoints.
    if mode not in ("linear", "random_walk"):
        # A linear trend and a random walk require different per-second inputs.
        raise generators.ScenarioError("mode must be linear or random_walk")
    # Convert the starting wavelength and signed daily movement from nm to metres for the frequency calculation.
    wavelength_m = lambda_nm * 1e-9
    change_m = wavelength_sign * drift_nm_per_24h * 1e-9
    # The conversion from wavelength to optical frequency requires two finite, positive endpoint wavelengths.
    if not (
        math.isfinite(wavelength_m) and math.isfinite(change_m) and min(wavelength_m, wavelength_m + change_m) > 0
    ):
        # Crossing zero wavelength would make the requested frequency span undefined.
        raise generators.ScenarioError("laser drift must start and end at a positive finite wavelength")
    frequency_change_24h_hz = physics_frequency_shift_hz(wavelength_m, change_m)
    # A signed percentage change multiplies the starting linear power by one plus the change divided by 100.
    power_ratio = 1.0 + power_sign * power_drift_pct_per_24h / 100.0
    # Decibels require a strictly positive final power relative to the initial power.
    if not math.isfinite(power_ratio) or power_ratio <= 0:
        # A power of zero would yield an infinite dB step.
        raise generators.ScenarioError("laser drift must end at a positive finite optical power")
    # The power gain in dB is ten times the base-ten logarithm of the linear power ratio.
    power_change_24h_db = 10.0 * math.log10(power_ratio)
    elements = validation_element_indices(lines)
    component_options = dict(
        elements=elements, slow=compressible, stream="scenario_laser_drift", provenance="printed", source="YOLE"
    )
    # A linear drift reaches the chosen daily endpoint deterministically.
    if mode == "linear":
        # Divide the total change by seconds per day and set the random increment to zero.
        components = (
            generators.assembly_random_walk(
                "laser.dfreq_hz",
                knot_s=knot_s,
                sigma_per_rt_s=0.0,
                drift_per_s=frequency_change_24h_hz / _DAY_S,
                label="laser_freq_drift",
                note="linear drift at the 24 h limit",
                **component_options,
            ),
            generators.assembly_random_walk(
                "laser.power_delta_db",
                knot_s=knot_s,
                sigma_per_rt_s=0.0,
                drift_per_s=power_change_24h_db / _DAY_S,
                label="laser_power_drift",
                note="linear drift at the 24 h limit",
                **component_options,
            ),
        )
    else:
        threshold_sigma = 3.48  # derived - 4 (1 - Phi(z)) = 1e-3
        components = (
            generators.assembly_random_walk(
                "laser.dfreq_hz",
                knot_s=knot_s,
                sigma_per_rt_s=abs(frequency_change_24h_hz) / threshold_sigma / math.sqrt(_DAY_S),
                common=common,
                label="laser_freq_drift",
                note="random walk, 1e-3 to exceed the 24 h limit",
                **component_options,
            ),
            generators.assembly_random_walk(
                "laser.power_delta_db",
                knot_s=knot_s,
                sigma_per_rt_s=abs(power_change_24h_db) / threshold_sigma / math.sqrt(_DAY_S),
                common=common,
                label="laser_power_drift",
                note="random walk",
                **component_options,
            ),
        )
    return generators.Scenario(
        name="laser_drift",
        components=components,
        time_compression=time_compression,
        description=f"laser drift ({mode}): {drift_nm_per_24h} nm and {power_drift_pct_per_24h} % per 24 h",
    )


# emulate a thermal disturbance by moving laser wavelengths without heating the die.
# the published sweep is 50 nm/s over 4 nm.
# the read-off period is about 0.44 s, giving 0.08 s ramps and inferred 0.14 s plateaus.
# heating direction moves the laser blue first, matching the relative detuning caused by a red-shifting ring.
# the sweep corresponds to 800 K/s at 62.5 pm/K or 582 K/s at 85.86 pm/K.
# move all lines unless a line selection is supplied.
def assembly_laser_sweep_emulation(
    *,
    rate_nm_per_s: float = SWEEP_RATE_NM_PER_S,  # rate_nm_per_s = speed (nm/s) - magnitude of the wavelength slope on each scan ramp - type float scalar
    span_nm: float = SWEEP_SPAN_NM,  # span_nm = span (nm) - wavelength distance between the two ends of the scan - type float scalar
    period_s: float = SWEEP_PERIOD_S,  # period_s = period (s) - duration of a full disturbance cycle - type float scalar
    lines: int | Sequence[int] | None = None,  # lines = selection (1) - indices of affected laser lines or None for all lines - type int | Sequence[int] | None
    direction: str = 'heating',  # direction = direction (1) - heating scans to shorter wavelengths and cooling scans to longer wavelengths - type str scalar
    t0_s: float = 0.0,  # t0_s = start (s) - time on the experiment clock when the disturbance begins - type float scalar
    lambda_nm: float = LAMBDA_REF_M * 1000000000.0,  # lambda_nm = reference (nm) - initial wavelength at which motion is converted to frequency - type float scalar
) -> (
    generators.Scenario  # return = scenario (Hz) - frequency sweep equivalent to the specified motion in reference wavelength - type generators.Scenario
):
    # Moving the wavelength in opposite directions emulates heating or cooling the ring.
    if direction not in ("heating", "cooling"):
        # The requested direction determines the sign of laser motion.
        raise generators.ScenarioError("direction must be heating or cooling")
    # The specified span and speed determine how long it takes to move from one endpoint to the other.
    if not (math.isfinite(span_nm) and span_nm > 0 and math.isfinite(rate_nm_per_s) and rate_nm_per_s > 0):
        # A stationary or unbounded scan cannot traverse the requested positive wavelength range.
        raise generators.ScenarioError("laser sweep span and rate must be positive and finite")
    # Each ramp takes distance divided by speed. Share the remaining cycle time between the two end plateaus.
    ramp_s = span_nm / rate_nm_per_s
    plateau_s = (period_s - 2 * ramp_s) / 2
    # Both ramps must finish within one cycle.
    if plateau_s < 0:
        # A negative hold time means the specified rate is too slow for this span and period.
        raise generators.ScenarioError(f"two {ramp_s} s ramps do not fit in a {period_s} s period")
    # Each selected line receives the same frequency offset calculated at lambda_nm.
    # Heating a ring moves its resonance red. Scanning the laser blue produces the same direction of relative detuning.
    change_m = (-span_nm if direction == "heating" else span_nm) * 1e-9
    component = generators.Component(
        "laser.dfreq_hz",
        "wavelength_sweep",
        period_s=period_s,
        params=(ramp_s, plateau_s, ramp_s, lambda_nm * 1e-9, change_m),
        elements=validation_element_indices(lines),
        t0_s=t0_s,
        label="laser_sweep",
        stream="scenario_laser_sweep",
        provenance="printed",
        source="SIB",
        note="The published example uses 50 nm/s over 4 nm. Its 0.44 s period is read off and the plateaus are inferred.",
    )
    return generators.Scenario(
        name="laser_sweep_emulation",
        components=(component,),
        description=f"laser sweep {rate_nm_per_s} nm/s over {span_nm} nm, period {period_s} s",
    )


# [laser failover] Laser failover — a spare laser, auto-tuned to the dead line's wavelength, is swapped in.
# this is a simultaneous step in wavelength and power (YOLE, HOTI26 via the textbook Ch16-Ch18).
# the step sizes and the switch-over gap are not published (assumed) — `dfreq_step_ghz` 10 GHz (inside the +-15 GHz Guide accuracy population. CAL-12b checks that population), `dpower_db` -1 dB, `gap_s` 0 s (instant).
# with gap_s > 0 the line is dark for that long first.
def assembly_laser_failover(
    *,
    line: int = 0,  # line = line (1) - zero-based index of the failed laser line - type int scalar
    t_fail_s: float = 0.01,  # t_fail_s = failure (s) - instant when the original laser disappears - type float scalar
    gap_s: float = 0.0,  # gap_s = gap (s) - dark interval before the spare laser supplies power - type float scalar
    dfreq_step_ghz: float = 10.0,  # dfreq_step_ghz = offset (GHz) - spare laser frequency minus the failed laser frequency - type float scalar
    dpower_db: float = -1.0,  # dpower_db = offset (dB) - spare laser power relative to the failed laser power - type float scalar
) -> (
    generators.Scenario  # return = scenario (Hz and dB) - laser replacement including the dark gap and residual power and frequency steps - type generators.Scenario
):
    # The gap is the time the line stays dark between losing one laser and switching in the spare.
    if not math.isfinite(gap_s) or gap_s < 0:
        # A negative gap would switch the replacement on before the original fails.
        raise generators.ScenarioError("laser failover gap_s must be finite and nonnegative")
    elements = (validation_scenario_index(line, "laser line"),)
    # At the end of the gap the spare supplies its own optical frequency and power.
    t_on = t_fail_s + gap_s
    components = [
        generators.assembly_step(
            "laser.dfreq_hz",
            t_on,
            dfreq_step_ghz * 1e9,
            elements=elements,
            label="failover_freq",
            stream="scenario_failover",
            provenance="assumed",
            source="YOLE",
            note="spare laser residual tuning error (assumed size)",
        ),
        generators.assembly_step(
            "laser.power_delta_db",
            t_on,
            dpower_db,
            elements=elements,
            label="failover_power",
            stream="scenario_failover",
            provenance="assumed",
            source="YOLE",
            note="spare laser power difference (assumed size)",
        ),
    ]
    # An instantaneous switch has no dark interval. A positive gap suppresses all light on this line until the spare arrives.
    if gap_s > 0:
        components.append(
            generators.assembly_pulse(
                "laser.line_enable",
                t_fail_s,
                t_on,
                -1.0,
                elements=elements,
                label="failover_dark",
                stream="scenario_failover",
                provenance="assumed",
                note="line dark during the switch-over",
            )
        )
    return generators.Scenario(
        name="laser_failover",
        components=tuple(components),
        description=f"failover of line {line} at {t_fail_s} s: {dfreq_step_ghz} GHz, {dpower_db} dB",
    )


# switch laser lines on or off with time-ordered `(time_s, lines, on)` events.
# all lines start enabled.
# an off line has zero power.
# the signal is a power factor bounded between zero and one, represented by right-continuous steps.
def assembly_line_enable(
    *,
    events: Sequence[Sequence[Any]] = ((0.01, 0, False),),  # events = events (s and flags) - ordered time, laser indices and on/off choice for every switch - type Sequence[Sequence[Any]]
) -> (
    generators.Scenario  # return = scenario (1) - per-line optical power gates on the supplied event clock - type generators.Scenario
):
    per_line: dict[int, list[tuple[float, float]]] = {}
    # Build a separate history for each laser line that appears in the event list.
    for event in events:
        # Each event needs a time, an addressed line or group of lines, and a new enabled state.
        if len(event) != 3:
            # Missing or extra fields make the switch command ambiguous.
            raise generators.ScenarioError("a line event needs time_s, line indices and an on/off flag")
        time_s, lines, on = event
        # Accept YAML booleans and digital zero or one. A quoted word is a nonempty string even when it reads false.
        if not isinstance(on, (bool, np.bool_, int, np.integer)) or on not in (0, 1):
            # Reject ambiguous values before they can silently turn a line on.
            raise generators.ScenarioError("line enable must be true or false, or the integer 1 or 0")
        selected = validation_element_indices(lines)
        # Each line's history needs the physical index to which the switch applies.
        if selected is None:
            # Give the affected line numbers explicitly for an event that changes several lines.
            raise generators.ScenarioError("a line event needs explicit laser line indices")
        # Put the same command into each addressed line's independent schedule.
        for line_index in selected:
            per_line.setdefault(line_index, []).append((float(time_s), float(on)))
    components = []
    # Sort the lines for reproducible records and sort events by time alone so a later command at the same instant wins.
    for line_index, line_events in sorted(per_line.items()):
        line_events.sort(key=itemgetter(0))
        # All lines start on. The listed command becomes active at its own timestamp.
        components.append(
            assembly_event_schedule(
                "laser.line_enable",
                [e[0] for e in line_events],
                [1.0] + [e[1] for e in line_events],
                elements=(line_index,),
                label=f"line_enable_{line_index}",
                stream="scenario_line_enable",
                provenance="assumed",
                source="",
                note="line enable schedule (07 P1-12)",
            )
        )
    return generators.Scenario(
        name="line_enable", components=tuple(components), description=f"line enable events {list(events)}"
    )


# optical path - connector re-mates and fibre loss


# [connector remate / Ch18 A9] Ten connector re-mates (printed count, LM26-S via textbook Ch17 connector remate).
# each insertion redraws the fibre-to-chip coupling loss — a power step, not a detuning.
# the loss per insertion is ~ N(mean, sigma) per facet, with mean 0.43 dB and mean + 3 sigma 1.48 dB (literature, [ECTC] via textbook Ch18), so sigma = 0.35 dB (derived).
# the signal is the change against the nominal loss (the nominal chip_input_loss_db is taken to include the mean).
# it is clipped so that the loss never drops below zero.
# Re-mate j happens at t0_s + j*interval_s (the interval is assumed. the published test re-measured after each insertion).
# with `dark_s` > 0 every line is dark for that long at each insertion (assumed).
# After the last re-mate the level holds.
# the draws come from the counter RNG (stream scenario_remate), so each world b has its own sequence.
def assembly_connector_remate(
    *,
    n_remates: int = REMATE_N,  # n_remates = count (1) - number of connector insertions to simulate - type int scalar
    interval_s: float = 1.0,  # interval_s = interval (s) - time from one insertion to the next - type float scalar
    t0_s: float = 0.5,  # t0_s = start (s) - time on the experiment clock when the disturbance begins - type float scalar
    mean_db: float = REMATE_MEAN_DB,  # mean_db = mean (dB) - nominal insertion loss already included in the optical path - type float scalar
    sigma_db: float | None = None,  # sigma_db = spread (dB) - standard deviation of insertion loss at each re-mate - type float | None
    dark_s: float = 0.0,  # dark_s = gap (s) - time the connector remains open during one insertion - type float scalar
) -> (
    generators.Scenario  # return = scenario (dB) - random insertion losses and optional dark periods for repeated connector insertion - type generators.Scenario
):
    n_remates = validation_scenario_index(n_remates, "connector re-mate count")
    # Each connector insertion begins a new loss interval.
    if n_remates < 1 or not math.isfinite(interval_s) or interval_s <= 0:
        # At least one insertion and positive elapsed time are needed to define these draws.
        raise generators.ScenarioError("connector re-mates need a positive count and a finite positive interval")
    # The dark gap is limited by the time between insertions.
    if not math.isfinite(dark_s) or not 0 <= dark_s < interval_s:
        # A gap lasting the whole interval would prevent the reconnected power from being observed.
        raise generators.ScenarioError("dark_s must be nonnegative and shorter than interval_s")
    # Nominal insertion loss is the nonnegative optical attenuation already included before the first re-mate.
    if not math.isfinite(mean_db) or mean_db < 0:
        # A negative nominal loss would make a passive connector amplify light.
        raise generators.ScenarioError("mean connector insertion loss must be finite and nonnegative")
    # The published upper value is the mean plus three standard deviations. Divide the excess by three unless a spread is supplied.
    loss_sigma_db = (REMATE_MEAN_PLUS_3SIGMA_DB - REMATE_MEAN_DB) / 3.0 if sigma_db is None else float(sigma_db)
    end_s = t0_s + n_remates * interval_s
    # Draw a change about nominal loss and bound it below by minus nominal, keeping the total attenuation nonnegative.
    components = [
        generators.assembly_random_levels(
            "optical.input_loss_delta_db",
            interval_s=interval_s,
            dist="normal",
            a=0.0,
            b=loss_sigma_db,
            lo=-mean_db,
            t0_s=t0_s,
            t1_s=end_s,
            hold_after=True,
            label="remate_loss",
            stream="scenario_remate",
            provenance="literature",
            source="textbook-REF",
            note="[ECTC] facet coupling 0.43 dB mean, 1.48 dB mean+3 sigma (textbook Ch18 A9)",
        )
    ]
    # A finite opening interrupts transmission as well as changing the subsequent coupling loss.
    if dark_s > 0:
        # The dark fraction of each re-mate period is opening time divided by the interval between insertions.
        components.append(
            generators.assembly_square(
                "laser.line_enable",
                interval_s,
                dark_s / interval_s,
                amp=-1.0,
                t0_s=t0_s,
                t1_s=end_s,
                label="remate_dark",
                stream="scenario_remate",
                provenance="assumed",
                note="connector open during each insertion",
            )
        )
    return generators.Scenario(
        name="connector_remate",
        components=tuple(components),
        description=f"{n_remates} re-mates every {interval_s} s from {t0_s} s, sigma {loss_sigma_db:.3g} dB",
    )


# a deterministic fibre-loss step.
# the default +1.05 dB is the 3-sigma change of one re-mate (derived from [ECTC] via textbook Ch18).
def assembly_fibre_loss_step(
    *,
    t_s: float = 0.01,  # t_s = time (s) - instant of the requested change - type float scalar
    delta_db: float = REMATE_MEAN_PLUS_3SIGMA_DB - REMATE_MEAN_DB,  # delta_db = loss_change (dB) - increase in fibre insertion loss at the event - type float scalar
) -> (
    generators.Scenario  # return = scenario (dB) - change in the light lost before it enters the chip - type generators.Scenario
):
    component = generators.assembly_step(
        "optical.input_loss_delta_db",
        t_s,
        delta_db,
        label="fibre_loss_step",
        stream="scenario_fibre",
        provenance="literature",
        source="textbook-REF",
        note="3-sigma re-mate change (derived)",
    )
    return generators.Scenario(
        name="fibre_loss_step", components=(component,), description=f"fibre loss +{delta_db} dB at {t_s} s"
    )
