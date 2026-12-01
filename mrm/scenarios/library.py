# build named disturbance scenarios from published data and stated assumptions.
# each builder returns a `Scenario`.
# the registry maps names and aliases to builders.
# config `scenario.params` uses their keyword names and unit suffixes.
# keep four disturbance paths distinct.
# package temperature uses `thermal.t_base_k`.
# local heater power uses `thermal.aggressor_w`.
# XPU events use `thermal.xpu_rise_k`.
# laser wavelength changes use `laser.dfreq_hz` and do not heat the die directly.
# A1 and A2 specify a target at a victim ring, not a heater power.
# calibrate them through the thermal response before compilation.
# `aggressor_direct` instead accepts a user-chosen power waveform.
# published values and assumptions are recorded with provenance and source tags.
# the source inventory is in `docs/research/01_lightmatter_public.md`.
# the disturbance table is in `docs/research/04_thermal_and_control.md`.
# textbook scenario IDs identify the corresponding experiment.
# component labels, notes, and source strings enter scenario fingerprints.
# retain their wording so existing convergence certificates remain valid.

from __future__ import annotations

import inspect
import math
from collections.abc import Mapping, Sequence
from typing import Any

from mrm.scenarios.component_inputs import validation_element_indices, validation_scenario_index
from mrm.scenarios.wavelength import physics_frequency_shift_hz
from mrm.scenarios import generators
from mrm.scenarios.calibrate import LAMBDA_REF_M, LM_DLAMBDA_DT_M_PER_K, AggressorTarget
from mrm.scenarios.published_inputs import (
    AGGRESSOR_SITE, AGGRESSOR_PD_ADJACENT_SITE, _DAY_S, A1_T_MAX_C, A1_DELTA_T_K, A1_PERIOD_S, A1_T_BASE_C,
    A2_RATE_K_PER_S, A2_T_LOW_C, A2_T_HIGH_C, A2_PERIOD_S, SOAK_T_LOW_C, SOAK_T_HIGH_C, SOAK_CYCLE_S,
    SOAK_N_CYCLES, XPU_RATE_K_PER_S_RANGE, XPU_T_PEAK_RATE_S, LASER_DRIFT_NM_PER_24H,
    LASER_POWER_DRIFT_PCT_PER_24H, SWEEP_RATE_NM_PER_S, SWEEP_SPAN_NM, SWEEP_PERIOD_S, REMATE_N,
    REMATE_MEAN_DB, REMATE_MEAN_PLUS_3SIGMA_DB, SUN_STEP_S, SQUELCH_OMA_DBM, JUNCTION_RANGE_C, BIAS_RANGE_V,
)
from mrm.units import T0_K

__all__ = [
    "static", "a1_slide10_aggressor", "a2_808_aggressor", "a1_slide10_aggressor_pd_adjacent",
    "a2_808_aggressor_pd_adjacent", "AGGRESSOR_SITE", "AGGRESSOR_PD_ADJACENT_SITE", "soak", "xpu_power_step",
    "laser_drift",
    "laser_sweep_emulation", "connector_remate", "fibre_loss_step", "traffic_start_stop", "squelch", "idle",
    "training_pattern",
    "ones_density_steps", "bias_ripple", "bias_step", "laser_failover", "line_enable", "cold_start", "warm_start",
    "reloma_plane", "aggressor_direct", "aggressor_from_config",
    # published numbers (with provenance comments)
    "A1_T_MAX_C", "A1_DELTA_T_K", "A1_PERIOD_S", "A1_T_BASE_C", "A2_RATE_K_PER_S", "A2_T_LOW_C", "A2_T_HIGH_C",
    "A2_PERIOD_S", "SOAK_T_LOW_C", "SOAK_T_HIGH_C", "SOAK_CYCLE_S", "SOAK_N_CYCLES", "XPU_RATE_K_PER_S_RANGE",
    "XPU_T_PEAK_RATE_S", "LASER_DRIFT_NM_PER_24H", "LASER_POWER_DRIFT_PCT_PER_24H", "SWEEP_RATE_NM_PER_S",
    "SWEEP_SPAN_NM", "SWEEP_PERIOD_S", "REMATE_N", "REMATE_MEAN_DB", "REMATE_MEAN_PLUS_3SIGMA_DB",
    "SUN_STEP_S", "SQUELCH_OMA_DBM", "JUNCTION_RANGE_C", "BIAS_RANGE_V",
]

# base

# hold the base temperature constant.
# use the default 25 degC if no value is supplied.
def static(*, ambient_c: float | None = None) -> generators.Scenario:
    defaults = {} if ambient_c is None else {"thermal.t_base_k": _c_to_k(ambient_c)}
    return generators.Scenario(name="static", defaults=defaults, description="constant ambient, no disturbance")


# on-die aggressors (path 2 - heater power into the ROM)

# build the A1 slide-10 rectified-sine aggressor target at the victim ring.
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
def a1_slide10_aggressor(*, site: str = "aggressor", victim_ring: int = 0, referencing: str = "resonance",
                         waveform: str = "rectified_sine", t_max_c: float = A1_T_MAX_C,
                         delta_t_k: float = A1_DELTA_T_K, period_s: float = A1_PERIOD_S,
                         t_base_c: float = A1_T_BASE_C, phase_s: float = 0.0, thermometer_fraction: float = 1.0,
                         dlambda_dt_ref_pm_per_k: float | None = None, set_base: bool = True) -> generators.Scenario:
    if waveform not in ("rectified_sine", "symmetric_triangle"):
        raise generators.ScenarioError(f"A1 waveform must be rectified_sine or symmetric_triangle, got {waveform!r}")
    reference_slope_m_per_k = LM_DLAMBDA_DT_M_PER_K if dlambda_dt_ref_pm_per_k is None else dlambda_dt_ref_pm_per_k * 1e-12
    common = dict(units=referencing, period_s=float(period_s), t_base_k=_c_to_k(t_base_c), delta_k=float(delta_t_k),
                  s_ref_m_per_k=reference_slope_m_per_k, thermometer_fraction=thermometer_fraction,
                      name="A1 slide-10 aggressor",
                  provenance="read-off", source="LM26-S",
                  note="slide 10 temperature panel; rectified-sine fit 0.34 degC rms (01 verification log item 5)")
    if waveform == "rectified_sine":
        target = AggressorTarget(form="rectified_sine", t_max_k=_c_to_k(t_max_c), phase_s=float(phase_s), **common)
    else:
        # start the triangle at its maximum to match the rectified-sine phase.
        target = AggressorTarget(form="trapezoid", t_low_k=_c_to_k(t_max_c - delta_t_k), rise_s=period_s / 2,
            high_s=0.0,
                              fall_s=period_s / 2, phase_s=float(phase_s) + period_s / 2, **common)
    # a base-temperature profile replaces this default when scenarios are stacked.
    # scenario.ambient_c can also override it.
    defaults = {"thermal.t_base_k": _c_to_k(t_base_c)} if set_base else {}
    return generators.Scenario(
        name="a1_slide10_aggressor", defaults=defaults,
        aggressors=(generators.AggressorSpec(site=site, victim_ring=victim_ring, target=target,
                                             note="power calibrated so that the victim ring follows the target"),),
        description=f"A1 slide-10 aggressor ({waveform}, {referencing} referencing): {t_max_c} - {delta_t_k} "
                    f"|sin(pi t/{period_s})| degC at ring {victim_ring}",
        provenance=({"item": "A1 trajectory", "value": [t_max_c, delta_t_k, period_s], "provenance": "read-off",
                     "source": "LM26-S", "note": "01 verification log item 5 (rectified sine, corrected)"},
                    {"item": "15 GHz/degC", "value": reference_slope_m_per_k, "provenance": "printed",
                        "source": "LM26-P",
                     "note": "aside in section 1; used only to express printed degC as resonance"},
                    {"item": "A1 base temperature", "value": t_base_c, "provenance": "assumed", "source": "LM26-P",
                     "note": "package at the printed 25 degC lower end during the run (signal default)"}))


# build A2 from the paper's stated 808 K/s, temperature range, and period.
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
# apply the same target referencing and power calibration as A1.
# CAL-13b checks the stated rate.
# the published run may use the same heater as A1.
def a2_808_aggressor(*, site: str = "aggressor", victim_ring: int = 0, referencing: str = "resonance",
                     reading: str = "symmetric_triangle", rate_k_per_s: float = A2_RATE_K_PER_S,
                     t_low_c: float = A2_T_LOW_C, t_high_c: float | None = None, period_s: float = A2_PERIOD_S,
                     t_base_c: float | None = None, thermometer_fraction: float = 1.0,
                     dlambda_dt_ref_pm_per_k: float | None = None, set_base: bool = True) -> generators.Scenario:
    if reading not in ("symmetric_triangle", "rectified_sine", "one_sided_sawtooth", "ramp_per_period"):
        raise generators.ScenarioError(f"unknown A2 reading {reading!r}")
    reference_slope_m_per_k = LM_DLAMBDA_DT_M_PER_K if dlambda_dt_ref_pm_per_k is None else dlambda_dt_ref_pm_per_k * 1e-12
    base_c = t_low_c if t_base_c is None else t_base_c                 # base temperature, degC
    if reading == "one_sided_sawtooth":
        high_c = A2_T_HIGH_C if t_high_c is None else t_high_c
        swing_k = high_c - t_low_c
        rise_s = swing_k / rate_k_per_s
        if rise_s >= period_s:
            raise generators.ScenarioError(f"one-sided sawtooth: a {swing_k} K ramp at {rate_k_per_s} K/s does not fit in "
                                           f"{period_s} s")
        shape = dict(form="trapezoid", t_low_k=_c_to_k(t_low_c), rise_s=rise_s, high_s=0.0, fall_s=period_s - rise_s)
    elif reading == "ramp_per_period":
        swing_k = rate_k_per_s * period_s if t_high_c is None else t_high_c - t_low_c
        ramp_s = swing_k / rate_k_per_s                                  # = period_s for the printed numbers
        shape = dict(form="trapezoid", t_low_k=_c_to_k(t_low_c), rise_s=ramp_s, high_s=0.0, fall_s=ramp_s)
        period_s = 2.0 * ramp_s                                     # the cycle is two ramps
    else:
        swing_k = rate_k_per_s * period_s if t_high_c is None else t_high_c - t_low_c
        if reading == "symmetric_triangle":
            shape = dict(form="trapezoid", t_low_k=_c_to_k(t_low_c), rise_s=period_s / 2, high_s=0.0,
                         fall_s=period_s / 2)
        else:
            shape = dict(form="rectified_sine", t_max_k=_c_to_k(t_low_c + swing_k))
    target = AggressorTarget(units=referencing, period_s=float(period_s), t_base_k=_c_to_k(base_c),
        delta_k=float(swing_k),
                          s_ref_m_per_k=reference_slope_m_per_k, thermometer_fraction=thermometer_fraction,
                          name=f"A2 808 degC/s ({reading})", provenance="printed", source="LM26-P",
                          note="section 3.2; waveform not published, reading is a hypothesis (01 D7)", **shape)
    defaults = {"thermal.t_base_k": _c_to_k(base_c)} if set_base else {}     # a default - stacks with soak / cold start
    return generators.Scenario(
        name="a2_808_aggressor", defaults=defaults,
        aggressors=(generators.AggressorSpec(site=site, victim_ring=victim_ring, target=target),),
        description=f"A2 808 degC/s aggressor, reading {reading}, dT {swing_k:.4g} K, period {period_s} s",
        provenance=({"item": "A2", "value": [rate_k_per_s, t_low_c, period_s], "provenance": "printed",
                     "source": "LM26-P", "note": f"reading {reading} (hypothesis)"},))


# Provenance note of the two *_pd_adjacent stress scenarios (also appended to their description).
_PD_ADJACENT_NOTE = ("STRESS test of monitor dark-current runaway, not a realistic layout: the aggressor at the layout "
                     f"site {AGGRESSOR_PD_ADJACENT_SITE!r} (g26: (0, 30) um, 5 um from ring 0's monitor PD, the former "
                     "default). Every ring sees the same aggressor as in the default scenario (same ring-to-site "
                     "distances, same calibrated power); only the monitor-PD paths differ (the die sensor's too under "
                     "the FEM ROM, by ~2 %): the calibrated power heats ring 0's PD to hundreds of degC and its "
                     "Arrhenius dark current drags every monitor lock")


# build the A1 monitor-heating stress case with a fixed aggressor site.
# accept A1 options except `site`.
# the g26 stress site is at (0, 30) um, 5 um from ring 0's photodiode.
# it is not a realistic layout.
# calibrated power can heat that observer above 600 degC in the interim model and drive large dark current.
# ring-to-source distances and calibrated ring heating match the default A1 site.
# only the photodiode paths differ in that interim comparison.
def a1_slide10_aggressor_pd_adjacent(**kw) -> generators.Scenario:
    if "site" in kw:
        raise generators.ScenarioError(
            "a1_slide10_aggressor_pd_adjacent fixes the site; use a1_slide10_aggressor(site=...)")
    scenario = a1_slide10_aggressor(site=AGGRESSOR_PD_ADJACENT_SITE, **kw)
    return scenario.assembly_scenario_variant(name="a1_slide10_aggressor_pd_adjacent",
                      description=f"{scenario.description} at site {AGGRESSOR_PD_ADJACENT_SITE} [{_PD_ADJACENT_NOTE}]",
                      provenance=scenario.provenance + ({"item": "aggressor site", "value": AGGRESSOR_PD_ADJACENT_SITE,
                                                   "provenance": "assumed", "source": "MODEL",
                                                   "note": _PD_ADJACENT_NOTE},))


# build the A2 monitor-heating stress case at the fixed photodiode-adjacent site.
# accept A2 options except `site`.
# use the A1 stress layout with the A2 target.
# in g26, the symmetric-triangle case takes PD0 above 300 degC after about 25 ms.
# this tests dark-current sensitivity and does not represent a realistic layout.
def a2_808_aggressor_pd_adjacent(**kw) -> generators.Scenario:
    if "site" in kw:
        raise generators.ScenarioError("a2_808_aggressor_pd_adjacent fixes the site; use a2_808_aggressor(site=...)")
    scenario = a2_808_aggressor(site=AGGRESSOR_PD_ADJACENT_SITE, **kw)
    return scenario.assembly_scenario_variant(name="a2_808_aggressor_pd_adjacent",
                      description=f"{scenario.description} at site {AGGRESSOR_PD_ADJACENT_SITE} [{_PD_ADJACENT_NOTE}]",
                      provenance=scenario.provenance + ({"item": "aggressor site", "value": AGGRESSOR_PD_ADJACENT_SITE,
                                                   "provenance": "assumed", "source": "MODEL",
                                                   "note": _PD_ADJACENT_NOTE},))


# give the stress builder the base builder's signature minus `site` (registry.create checks params on it).
def _without_site(fn, base):
    signature = inspect.signature(base)
    fn.__signature__ = signature.replace(parameters=[p for p in signature.parameters.values() if p.name != "site"])
    return fn


_without_site(a1_slide10_aggressor_pd_adjacent, a1_slide10_aggressor)
_without_site(a2_808_aggressor_pd_adjacent, a2_808_aggressor)


# drive a named aggressor site with a stated power waveform in W.
# accept square, sawtooth, burst, triangle, rectified-sine, or constant power.
# period, phase, and burst durations are in seconds.
# power is a user choice and needs no target calibration.
# reject the obsolete parabolic option because the slide-10 fit describes temperature.
# use A1 to reproduce that target.
def aggressor_direct(*, site: str = "aggressor", waveform: str = "square", power_w: float = 0.1,
                     period_s: float = 0.1, duty: float = 0.5, fall_s: float = 0.0, phase_s: float = 0.0,
                     burst_on_s: float = 0.0, burst_off_s: float = 0.0, t0_s: float = 0.0,
                     provenance: str = "assumed", victim_ring: int = 0) -> generators.Scenario:
    component_options = dict(site=site, phase_s=phase_s, t0_s=t0_s, label=f"aggressor_direct:{site}",
        stream="scenario_aggressor",
              provenance=provenance, source="", note=f"direct {waveform} power waveform")
    if waveform == "parabolic":
        raise generators.ScenarioError("waveform 'parabolic' was the uncorrected slide-10 reading; the shape is a "
                                       "rectified sine of the TEMPERATURE (docs/research/01_lightmatter_public.md, "
                                       "verification log item 5): use a1_slide10_aggressor with a target, or "
                                       "waveform='rectified_sine' for a power waveform")
    if waveform == "square":
        component = generators.assembly_square("thermal.aggressor_w", period_s, duty, amp=power_w, **component_options)
    elif waveform == "burst":
        if burst_on_s <= 0:
            raise generators.ScenarioError("burst needs burst_on_s > 0")
        component = generators.assembly_constant("thermal.aggressor_w", power_w, **component_options)
    elif waveform == "sawtooth":
        component = generators.assembly_sawtooth("thermal.aggressor_w", period_s, fall_s=fall_s, amp=power_w,
            **component_options)
    elif waveform == "triangle":
        component = generators.assembly_triangle("thermal.aggressor_w", period_s, amp=power_w, **component_options)
    elif waveform == "rectified_sine":
        component = generators.assembly_rectified_sine("thermal.aggressor_w", period_s, amp=power_w, **component_options)
    elif waveform == "const":
        component = generators.assembly_constant("thermal.aggressor_w", power_w, **component_options)
    else:
        raise generators.ScenarioError(f"unknown aggressor waveform {waveform!r}")
    if burst_on_s > 0:
        component = generators.assembly_burst(component, burst_on_s, burst_off_s)
    record = {"provenance": provenance, "source": "", "note": f"direct power waveform {waveform}"}
    return generators.Scenario(name="aggressor_direct",
                               aggressors=(generators.AggressorSpec(site=site, victim_ring=victim_ring,
                                                                    power=(component,), record=record),),
                               description=f"direct aggressor power {waveform} {power_w} W at {site}")


# build the local aggressor from config maps for the source and target.
# with a target, select A1 or A2 and defer power calibration.
# without a target, interpret the source map as a direct power waveform.
# reject source waveform options that conflict with a target that must determine that power.
def aggressor_from_config(aggressor: Mapping[str, Any] | None,
                          target: Mapping[str, Any] | None) -> generators.Scenario:
    source_options = dict(aggressor or {})
    target_options = dict(target or {})
    site = source_options.pop("site", "aggressor")
    if not target_options:
        try:
            return aggressor_direct(site=site, **source_options)
        except TypeError as e:
            raise generators.ScenarioError(f"scenario.aggressor: {e}") from None
    trajectory = str(target_options.pop("trajectory", target_options.pop("name", "a1"))).lower()
    units = target_options.pop("units", "resonance")
    victim = int(source_options.pop("victim_ring", target_options.pop("victim_ring", 0)))
    if source_options:
        raise generators.ScenarioError(f"scenario.aggressor keys {sorted(source_options)} conflict with scenario.target: a "
                                       f"target calibrates the power, so give the waveform under scenario.target")
    if trajectory in ("a1", "slide10", "a1_slide10_aggressor"):
        return a1_slide10_aggressor(site=site, victim_ring=victim, referencing=units, **target_options)
    if trajectory in ("a2", "808", "a2_808_aggressor"):
        return a2_808_aggressor(site=site, victim_ring=victim, referencing=units, **target_options)
    raise generators.ScenarioError(f"unknown target trajectory {trajectory!r}; known: a1, a2")


# base temperature (path 1) and XPU events (path 3)

# cycle the package base temperature for the read-off endurance test.
# defaults give 90 triangular cycles from 33 to 108 degC, each 20.3 minutes.
# the rate is about 0.123 K/s and total duration is 30.45 hours.
# hold the final temperature after the last cycle.
# these are read-offs of one experiment.
# time compression speeds up this slow signal.
# the load-time rule keeps its rate below one percent of the fast transient rate, limiting compression to about 170.
# report a compressed result only after the one-cycle convergence comparison at factors 1, 10, and 100 passes.
def soak(*, t_low_c: float = SOAK_T_LOW_C, t_high_c: float = SOAK_T_HIGH_C, cycle_s: float = SOAK_CYCLE_S,
         n_cycles: int = SOAK_N_CYCLES, start: str = "low", time_compression: float = 1.0,
         compressible: bool = True) -> generators.Scenario:
    if start not in ("low", "high"):
        raise generators.ScenarioError("start must be low or high")
    phase = 0.0 if start == "low" else cycle_s / 2
    total = n_cycles * cycle_s
    component = generators.assembly_triangle("thermal.t_base_k", cycle_s, amp=t_high_c - t_low_c, offset=_c_to_k(t_low_c),
                            absolute=True, slow=compressible, phase_s=phase, t1_s=total, hold_after=True, label="soak",
                            stream="scenario_soak", provenance="read-off", source="LM26-S",
                            note="slide 10 left: 33-108 degC, ~90 cycles of ~20.3 min, ~0.124 degC/s, 30.4 h")
    return generators.Scenario(name="soak", components=(component,), time_compression=time_compression,
        duration_s=total,
                               slow_cycle_s=cycle_s,
                               description=f"soak {t_low_c}-{t_high_c} degC, {n_cycles} x {cycle_s / 60:.1f} min "
                                           f"({(t_high_c - t_low_c) / (cycle_s / 2):.3f} degC/s)",
                               provenance=({"item": "soak", "value": [t_low_c, t_high_c, cycle_s, n_cycles],
                                            "provenance": "read-off", "source": "LM26-S",
                                            "note": "01 section 2.5, D5"},))


# add a die-wide temperature rise representing an XPU power-state change.
# the source gives peak rates from 10 to 120 K/s within about 30 ms.
# assume a raised-cosine rise of duration twice that peak-rate time.
# without `delta_k`, derive the rise from the requested rate, about 4.6 K for the defaults.
# an optional down event returns to the old state.
# add any slow package tail as a separate base-temperature profile.
# the plant adds this rise to the base.
def xpu_power_step(*, rate_k_per_s: float = XPU_RATE_K_PER_S_RANGE[1], t_peak_rate_s: float = XPU_T_PEAK_RATE_S,
                   t0_s: float = 0.01, delta_k: float | None = None,
                   t_down_s: float | None = None) -> generators.Scenario:
    rise_duration_s = 2.0 * t_peak_rate_s                                       # duration of the rise, s
    rise_k = 2.0 * rise_duration_s * rate_k_per_s / math.pi if delta_k is None else float(delta_k)
    components = [generators.assembly_smooth_step("thermal.xpu_rise_k", t0_s, rise_duration_s, amp=rise_k, label="xpu_up",
        stream="scenario_xpu",
                                    provenance="printed", source="textbook-REF",
                                    note=f"[MRVL] {rate_k_per_s} degC/s within ~{t_peak_rate_s * 1e3:.0f} ms "
                                         f"(secondary); raised-cosine shape assumed")]
    if t_down_s is not None:
        if t_down_s < t0_s + rise_duration_s:
            raise generators.ScenarioError("t_down_s must come after the rise has finished")
        components.append(generators.assembly_smooth_step("thermal.xpu_rise_k", t_down_s, rise_duration_s, amp=-rise_k,
            label="xpu_down",
                                            stream="scenario_xpu", provenance="assumed",
                                            note="return to the old state"))
    return generators.Scenario(name="xpu_power_step", components=tuple(components),
                               description=f"XPU power step: {rise_k:.3g} K at peak {math.pi * rise_k / (2 * rise_duration_s):.4g} degC/s")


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
def laser_drift(*, mode: str = "linear", drift_nm_per_24h: float = LASER_DRIFT_NM_PER_24H,
                power_drift_pct_per_24h: float = LASER_POWER_DRIFT_PCT_PER_24H, lines=None, common: bool = False,
                wavelength_sign: float = 1.0, power_sign: float = -1.0, knot_s: float = 60.0,
                lambda_nm: float = LAMBDA_REF_M * 1e9, compressible: bool = True,
                time_compression: float = 1.0) -> generators.Scenario:
    if mode not in ("linear", "random_walk"):
        raise generators.ScenarioError("mode must be linear or random_walk")
    wavelength_m = lambda_nm * 1e-9
    change_m = wavelength_sign * drift_nm_per_24h * 1e-9
    if not (math.isfinite(wavelength_m) and math.isfinite(change_m) and min(wavelength_m, wavelength_m + change_m) > 0):
        raise generators.ScenarioError("laser drift must start and end at a positive finite wavelength")
    frequency_change_24h_hz = physics_frequency_shift_hz(wavelength_m, change_m)
    power_change_24h_db = 10.0 * math.log10(1.0 + power_sign * power_drift_pct_per_24h / 100.0)          # dB per 24 h
    elements = validation_element_indices(lines)
    component_options = dict(elements=elements, slow=compressible, stream="scenario_laser_drift", provenance="printed",
              source="YOLE")
    if mode == "linear":
        components = (generators.assembly_random_walk("laser.dfreq_hz", knot_s=knot_s, sigma_per_rt_s=0.0,
                                        drift_per_s=frequency_change_24h_hz / _DAY_S, label="laser_freq_drift",
                                        note="linear drift at the 24 h limit", **component_options),
                 generators.assembly_random_walk("laser.power_delta_db", knot_s=knot_s, sigma_per_rt_s=0.0,
                                        drift_per_s=power_change_24h_db / _DAY_S, label="laser_power_drift",
                                        note="linear drift at the 24 h limit", **component_options))
    else:
        threshold_sigma = 3.48          # derived - 4 (1 - Phi(z)) = 1e-3
        components = (generators.assembly_random_walk("laser.dfreq_hz", knot_s=knot_s,
                                        sigma_per_rt_s=abs(frequency_change_24h_hz) / threshold_sigma / math.sqrt(_DAY_S), common=common,
                                        label="laser_freq_drift", note="random walk, 1e-3 to exceed the "
                                        "24 h limit", **component_options),
                 generators.assembly_random_walk("laser.power_delta_db", knot_s=knot_s,
                                        sigma_per_rt_s=abs(power_change_24h_db) / threshold_sigma / math.sqrt(_DAY_S), common=common,
                                        label="laser_power_drift", note="random walk", **component_options))
    return generators.Scenario(name="laser_drift", components=components, time_compression=time_compression,
                               description=f"laser drift ({mode}): {drift_nm_per_24h} nm and "
                                           f"{power_drift_pct_per_24h} % per 24 h")


# emulate a thermal disturbance by moving laser wavelengths without heating the die.
# the published sweep is 50 nm/s over 4 nm.
# the read-off period is about 0.44 s, giving 0.08 s ramps and inferred 0.14 s plateaus.
# heating direction moves the laser blue first, matching the relative detuning caused by a red-shifting ring.
# the sweep corresponds to 800 K/s at 62.5 pm/K or 582 K/s at 85.86 pm/K.
# move all lines unless a line selection is supplied.
def laser_sweep_emulation(*, rate_nm_per_s: float = SWEEP_RATE_NM_PER_S, span_nm: float = SWEEP_SPAN_NM,
                          period_s: float = SWEEP_PERIOD_S, lines=None, direction: str = "heating",
                          t0_s: float = 0.0, lambda_nm: float = LAMBDA_REF_M * 1e9) -> generators.Scenario:
    if direction not in ("heating", "cooling"):
        raise generators.ScenarioError("direction must be heating or cooling")
    if not (math.isfinite(span_nm) and span_nm > 0 and math.isfinite(rate_nm_per_s) and rate_nm_per_s > 0):
        raise generators.ScenarioError("laser sweep span and rate must be positive and finite")
    ramp_s = span_nm / rate_nm_per_s
    plateau_s = (period_s - 2 * ramp_s) / 2
    if plateau_s < 0:
        raise generators.ScenarioError(f"two {ramp_s} s ramps do not fit in a {period_s} s period")
    # Each selected line receives the same frequency offset calculated at lambda_nm.
    # Heating a ring moves its resonance red. Scanning the laser blue produces the same direction of relative detuning.
    change_m = (-span_nm if direction == "heating" else span_nm) * 1e-9
    component = generators.Component(
        "laser.dfreq_hz", "wavelength_sweep", period_s=period_s,
        params=(ramp_s, plateau_s, ramp_s, lambda_nm * 1e-9, change_m),
        elements=validation_element_indices(lines), t0_s=t0_s, label="laser_sweep", stream="scenario_laser_sweep",
        provenance="printed", source="SIB",
        note="The published example uses 50 nm/s over 4 nm. Its 0.44 s period is read off and the plateaus are inferred.")
    return generators.Scenario(name="laser_sweep_emulation", components=(component,),
                               description=f"laser sweep {rate_nm_per_s} nm/s over {span_nm} nm, period {period_s} s")


# [B2] Laser failover — a spare laser, auto-tuned to the dead line's wavelength, is swapped in.
# this is a simultaneous step in wavelength and power (YOLE, HOTI26 via the textbook Ch16-Ch18).
# the step sizes and the switch-over gap are not published (assumed) — `dfreq_step_ghz` 10 GHz (inside the +-15 GHz Guide accuracy population. CAL-12b checks that population), `dpower_db` -1 dB, `gap_s` 0 s (instant).
# with gap_s > 0 the line is dark for that long first.
def laser_failover(*, line: int = 0, t_fail_s: float = 0.01, gap_s: float = 0.0, dfreq_step_ghz: float = 10.0,
                   dpower_db: float = -1.0) -> generators.Scenario:
    t_on = t_fail_s + gap_s
    components = [generators.assembly_step("laser.dfreq_hz", t_on, dfreq_step_ghz * 1e9, elements=(validation_scenario_index(line, "laser line"),),
                             label="failover_freq", stream="scenario_failover", provenance="assumed", source="YOLE",
                             note="spare laser residual tuning error (assumed size)"),
             generators.assembly_step("laser.power_delta_db", t_on, dpower_db, elements=(validation_scenario_index(line, "laser line"),), label="failover_power",
                             stream="scenario_failover", provenance="assumed", source="YOLE",
                             note="spare laser power difference (assumed size)")]
    if gap_s > 0:
        components.append(generators.assembly_pulse("laser.line_enable", t_fail_s, t_on, -1.0, elements=(validation_scenario_index(line, "laser line"),),
                                      label="failover_dark", stream="scenario_failover", provenance="assumed",
                                      note="line dark during the switch-over"))
    return generators.Scenario(name="laser_failover", components=tuple(components),
                               description=f"failover of line {line} at {t_fail_s} s: {dfreq_step_ghz} GHz, "
                                           f"{dpower_db} dB")


# switch laser lines on or off with time-ordered `(time_s, lines, on)` events.
# all lines start enabled.
# an off line has zero power.
# the signal is a power factor bounded between zero and one, represented by right-continuous steps.
def line_enable(*, events: Sequence[Sequence[Any]] = ((0.01, 0, False),)) -> generators.Scenario:
    per_line: dict[int, list[tuple[float, float]]] = {}
    for event in events:
        time_s, lines, on = float(event[0]), event[1], bool(event[2])
        for line_index in validation_element_indices(lines) or ():
            per_line.setdefault(line_index, []).append((time_s, 1.0 if on else 0.0))
    components = []
    for line_index, line_events in sorted(per_line.items()):
        line_events.sort()
        components.append(_state_pwl("laser.line_enable", [e[0] for e in line_events],
            [1.0] + [e[1] for e in line_events],
                                elements=(line_index,), label=f"line_enable_{line_index}",
                                    stream="scenario_line_enable",
                                provenance="assumed", source="", note="line enable schedule (07 P1-12)"))
    return generators.Scenario(name="line_enable", components=tuple(components),
                               description=f"line enable events {list(events)}")


# optical path - connector re-mates and fibre loss

# [A6 / Ch18 A9] Ten connector re-mates (printed count, LM26-S via textbook Ch17 A6).
# each insertion redraws the fibre-to-chip coupling loss — a power step, not a detuning.
# the loss per insertion is ~ N(mean, sigma) per facet, with mean 0.43 dB and mean + 3 sigma 1.48 dB (literature, [ECTC] via textbook Ch18), so sigma = 0.35 dB (derived).
# the signal is the change against the nominal loss (the nominal chip_input_loss_db is taken to include the mean).
# it is clipped so that the loss never drops below zero.
# Re-mate j happens at t0_s + j*interval_s (the interval is assumed. the published test re-measured after each insertion).
# with `dark_s` > 0 every line is dark for that long at each insertion (assumed).
# After the last re-mate the level holds.
# the draws come from the counter RNG (stream scenario_remate), so each world b has its own sequence.
def connector_remate(*, n_remates: int = REMATE_N, interval_s: float = 1.0, t0_s: float = 0.5,
                     mean_db: float = REMATE_MEAN_DB, sigma_db: float | None = None, dark_s: float = 0.0) \
        -> generators.Scenario:
    loss_sigma_db = (REMATE_MEAN_PLUS_3SIGMA_DB - REMATE_MEAN_DB) / 3.0 if sigma_db is None else float(sigma_db)
    end_s = t0_s + n_remates * interval_s
    components = [generators.assembly_random_levels("optical.input_loss_delta_db", interval_s=interval_s, dist="normal", a=0.0,
                                      b=loss_sigma_db, lo=-mean_db, t0_s=t0_s, t1_s=end_s, hold_after=True,
                                          label="remate_loss",
                                      stream="scenario_remate", provenance="literature", source="textbook-REF",
                                      note="[ECTC] facet coupling 0.43 dB mean, 1.48 dB mean+3 sigma (textbook Ch18 "
                                           "A9)")]
    if dark_s > 0:
        if dark_s >= interval_s:
            raise generators.ScenarioError("dark_s must be shorter than interval_s")
        components.append(generators.assembly_square("laser.line_enable", interval_s, dark_s / interval_s, amp=-1.0, t0_s=t0_s,
                                       t1_s=end_s, label="remate_dark", stream="scenario_remate", provenance="assumed",
                                       note="connector open during each insertion"))
    return generators.Scenario(name="connector_remate", components=tuple(components),
                               description=f"{n_remates} re-mates every {interval_s} s from {t0_s} s, sigma {loss_sigma_db:.3g} "
                                           f"dB")


# a deterministic fibre-loss step.
# the default +1.05 dB is the 3-sigma change of one re-mate (derived from [ECTC] via textbook Ch18).
def fibre_loss_step(*, t_s: float = 0.01, delta_db: float = REMATE_MEAN_PLUS_3SIGMA_DB - REMATE_MEAN_DB) \
        -> generators.Scenario:
    component = generators.assembly_step("optical.input_loss_delta_db", t_s, delta_db, label="fibre_loss_step",
                        stream="scenario_fibre", provenance="literature", source="textbook-REF",
                        note="3-sigma re-mate change (derived)")
    return generators.Scenario(name="fibre_loss_step", components=(component,),
                               description=f"fibre loss +{delta_db} dB at {t_s} s")


# data path - traffic, squelch, idle and training patterns

# switch data traffic and its electrical heat inputs on, with an optional stop.
# off disables the driver, swing, and transitions.
# on uses nominal swing and independent bits with ones fraction p.
# their transition density is `2*p*(1-p)`, which is 0.5 for balanced scrambled traffic.
# junction and driver heating follow these changes.
def traffic_start_stop(*, t_start_s: float = 0.01, t_stop_s: float | None = None, rings=None,
                       ones_density: float = 0.5) -> generators.Scenario:
    ones_fraction = float(ones_density)
    transition_density = 2.0 * ones_fraction * (1.0 - ones_fraction)
    edges = [t_start_s] + ([t_stop_s] if t_stop_s is not None else [])
    def st(on, off):                    # state before the start, after the start (and after the stop)
        return [off, on] + ([off] if t_stop_s is not None else [])
    elements = validation_element_indices(rings)
    component_options = dict(elements=elements, stream="scenario_traffic", provenance="assumed", source="",
              note="traffic on/off state (07 P0-11)")
    components = (_state_pwl("data.driver_enable", edges, st(1.0, 0.0), label="traffic_driver", **component_options),
             _state_pwl("data.swing_scale", edges, st(1.0, 0.0), label="traffic_swing", **component_options),
             _state_pwl("data.transition_density", edges, st(transition_density, 0.0), label="traffic_td",
                 **component_options),
             _state_pwl("data.ones_density", edges, st(ones_fraction, 0.5), label="traffic_ones", **component_options))
    return generators.Scenario(name="traffic_start_stop", components=components,
                               description=f"traffic on at {t_start_s} s" + (f", off at {t_stop_s} s"
                                                                             if t_stop_s is not None else ""))


# reduce modulation swing during a window while keeping the driver enabled.
# the cited limit is at most -15 dBm OMA with mean optical power retained.
# model this as a swing factor, zero by default.
# data-derived error signals lose their modulation input.
# the additive swing change can stack with traffic start/stop, whose disabled swing is clipped back to zero.
def squelch(*, t_on_s: float = 0.01, t_off_s: float | None = None, residual_swing: float = 0.0, rings=None) \
        -> generators.Scenario:
    # add residual - 1 to the nominal swing factor.
    # the lower bound clips the result to zero when traffic is already off.
    component = generators.assembly_pulse("data.swing_scale", t_on_s, math.inf if t_off_s is None else t_off_s,
                         float(residual_swing) - 1.0, elements=validation_element_indices(rings), label="squelch",
                         stream="scenario_squelch", provenance="printed", source="OCP",
                         note="OCI squelch: <= -15 dBm OMA with average power kept")
    return generators.Scenario(name="squelch", components=(component,), description=f"squelch from {t_on_s} s")


# idle — the transmitter holds a constant level (`level` 0 or 1) between t0_s and t1_s — no transitions, ones
# density = level, driver on (thermal notes section 3.3).
# a lock that assumes balanced data misreads a constant level
# most.
def idle(*, t0_s: float = 0.01, t1_s: float | None = None, level: float = 0.0, rings=None) -> generators.Scenario:
    if level not in (0.0, 1.0, 0, 1):
        raise generators.ScenarioError("idle level must be 0 or 1")
    edges = [t0_s] + ([t1_s] if t1_s is not None else [])
    def st(v_idle, v_norm):             # state before t0_s, while idle (and after t1_s)
        return [v_norm, v_idle] + ([v_norm] if t1_s is not None else [])
    elements = validation_element_indices(rings)
    component_options = dict(elements=elements, stream="scenario_idle", provenance="assumed", source="",
        note="idle constant level")
    components = (_state_pwl("data.ones_density", edges, st(float(level), 0.5), label="idle_ones", **component_options),
             _state_pwl("data.transition_density", edges, st(0.0, 0.5), label="idle_td", **component_options))
    return generators.Scenario(name="idle", components=components, description=f"idle at level {level} from {t0_s} s")


# apply the statistics of a repeating bit word during a training window.
# ones density is the fraction of ones.
# transition density counts adjacent changes, including the wrap from the last bit to the first.
# the default 10 word gives 0.5 ones and one transition per bit. 1100 gives (0.5, 0.5), and 1111100000 gives (0.5, 0.2).
# these change pattern-dependent heating.
# outside the window, assume scrambled traffic with statistics (0.5, 0.5).
def training_pattern(*, bits: str = "10", t0_s: float = 0.01, duration_s: float | None = None,
                     rings=None) -> generators.Scenario:
    word = str(bits).strip()
    if not word or any(ch not in "01" for ch in word):
        raise generators.ScenarioError(f"bits must be a non-empty string of 0 and 1, got {bits!r}")
    word_length = len(word)
    ones_fraction = word.count("1") / word_length
    transition_density = sum(word[i] != word[(i + 1) % word_length] for i in range(word_length)) / word_length
    edges = [t0_s] + ([t0_s + duration_s] if duration_s is not None else [])

    def st(v_pat, v_norm):              # state before t0_s, during the pattern (and after it)
        return [v_norm, v_pat] + ([v_norm] if duration_s is not None else [])
    component_options = dict(elements=validation_element_indices(rings), stream="scenario_training", provenance="assumed", source="",
              note=f"training word {word!r}: ones {ones_fraction:.4g}, transitions {transition_density:.4g} per bit (derived)")
    components = (_state_pwl("data.ones_density", edges, st(ones_fraction, 0.5), label="training_ones",
        **component_options),
             _state_pwl("data.transition_density", edges, st(transition_density, 0.5), label="training_td",
                 **component_options))
    return generators.Scenario(name="training_pattern", components=components,
                               description=f"training word {word!r} (ones {ones_fraction:.3g}, transitions {transition_density:.3g}) from {t0_s} s")


# ones-density steps 0 -> 0.5 -> 1 every 200 ms (Sun et al., VLSI 2015 Fig. 5 — "random ones-density changed every 200 ms, including all-0 and all-1", printed. thermal notes, disturbance table, row "Data 1/0 balance changes").
# `mode='cycle'` repeats `levels` in order.
# `mode='random'` draws a level from `levels` at each step (counter RNG. `common` = the same data statistics on every ring).
# the transition density follows as 2 p (1 - p) (i.i.d. bits, derived) — 0 for all-0 and all-1.
def ones_density_steps(*, levels: Sequence[float] = (0.0, 0.5, 1.0), step_s: float = SUN_STEP_S,
                       mode: str = "cycle", t0_s: float = 0.0, rings=None, common: bool = True) -> generators.Scenario:
    level_values = [float(x) for x in levels]
    if not level_values or any(not 0.0 <= x <= 1.0 for x in level_values):
        raise generators.ScenarioError("levels must be in [0, 1]")
    elements = validation_element_indices(rings)
    component_options = dict(elements=elements, absolute=True, t0_s=t0_s, hold_before=True,
        stream="scenario_ones_density",
              provenance="printed", source="SUN15", note="ones density steps every 200 ms (Sun et al. 2015)")
    if mode == "cycle":
        n = len(level_values)
        times_s = []
        ones_values = []
        for i, x in enumerate(level_values):
            times_s += [i * step_s, (i + 1) * step_s]
            ones_values += [x, x]
        transition_values = [2 * x * (1 - x) for x in ones_values]
        components = (generators.assembly_linear_table("data.ones_density", times_s, ones_values, periodic=True, period_s=n * step_s,
            label="ones_cycle",
                                **component_options),
                 generators.assembly_linear_table("data.transition_density", times_s, transition_values, periodic=True,
                     period_s=n * step_s,
                                label="td_cycle", **component_options))
    elif mode == "random":
        components = (generators.assembly_random_levels("data.ones_density", interval_s=step_s, dist="choice",
            choices=level_values,
                                          common=common, link="ones_density", label="ones_random", **component_options),
                 generators.assembly_random_levels("data.transition_density", interval_s=step_s, dist="choice",
                     choices=level_values,
                                          common=common, link="ones_density", map="bernoulli_td", label="td_random",
                                          **component_options))
    else:
        raise generators.ScenarioError("mode must be cycle or random")
    return generators.Scenario(name="ones_density_steps", components=components,
                               description=f"ones density {mode} over {level_values} every {step_s} s")


# bias (an offset is always allowed - an absolute bias only when the scenario owns it)

# supply ripple on the modulator bias — a sine on `tx.bias_offset_v` (additive).
# There is no public number — 5 mV at 100 kHz is assumed (a switching-regulator residue. at about 50 pm/V it moves the resonance by about 0.25 pm).
# 100 kHz keeps 10 samples per period at the 1 us tick.
def bias_ripple(*, amplitude_v: float = 0.005, freq_hz: float = 100e3, rings=None, phase_s: float = 0.0,
                t0_s: float = 0.0) -> generators.Scenario:
    component = generators.assembly_sine("tx.bias_offset_v", 1.0 / freq_hz, amp=amplitude_v, elements=validation_element_indices(rings),
                        phase_s=phase_s, t0_s=t0_s, label="bias_ripple", stream="scenario_bias", provenance="assumed",
                        source="", note="supply ripple (assumed size and frequency)")
    return generators.Scenario(name="bias_ripple", components=(component,),
                               description=f"bias ripple {amplitude_v} V at {freq_hz} Hz")


# a bias droop or step of `delta_v` (V) at t_s (s) on `tx.bias_offset_v` (additive. the size is assumed).
def bias_step(*, t_s: float = 0.01, delta_v: float = -0.05, rings=None) -> generators.Scenario:
    component = generators.assembly_step("tx.bias_offset_v", t_s, delta_v, elements=validation_element_indices(rings), label="bias_step",
                        stream="scenario_bias", provenance="assumed", note="bias droop (assumed)")
    return generators.Scenario(name="bias_step", components=(component,),
        description=f"bias step {delta_v} V at {t_s} s")


# [A7] The relOMA plane — the base temperature is swept 0 -> 105 degC (the printed closed-loop range, LM26-S slide 9) at each bias of the printed 1.0-3.75 V axis, with the loop closed.
# the scenario OWNS tx.bias here (controller_interface.bind.tx.bias — scenario).
# each bias holds for one monotonic sweep of `sweep_s` (assumed) — up for even and down for odd bias indices, so the temperature is continuous (a 105 K jump between biases would unlock the loop).
# static locked maps are better done with the experiment kind locked_steady_state.
def reloma_plane(*, biases_v: Sequence[float] = (1.0, 1.5, 2.0, 2.25, 2.5, 3.0, 3.5, 3.75),
                 t_low_c: float = JUNCTION_RANGE_C[0], t_high_c: float = JUNCTION_RANGE_C[1],
                 sweep_s: float = 10.0) -> generators.Scenario:
    n_biases = len(biases_v)
    # a triangle (up for bias 0, down for bias 1, ...), so the base temperature never jumps by 105 K between biases
    base_temp = generators.assembly_triangle("thermal.t_base_k", 2.0 * sweep_s, amp=t_high_c - t_low_c,
                                    offset=_c_to_k(t_low_c), absolute=True, t1_s=n_biases * sweep_s, hold_after=True,
                                    label="reloma_temperature", stream="scenario_reloma", provenance="printed",
                                    source="LM26-S", note="0-105 degC closed-loop junction range")
    edges = [i * sweep_s for i in range(1, n_biases)]
    bias = _state_pwl("tx.bias_v", edges, list(biases_v), label="reloma_bias", stream="scenario_reloma",
                      provenance="printed", source="LM26-S", note="G26 bias axis 1.0-3.75 V")
    return generators.Scenario(name="reloma_plane", components=(base_temp, bias), duration_s=n_biases * sweep_s,
                               description=f"relOMA plane over {list(biases_v)} V x {t_low_c}-{t_high_c} degC")


# start-up (cold and warm start)

# [B5] Cold start in an unknown thermal environment — heaters at zero and no stored calibration (the factory calibration table is withheld from the controller).
# the ambient is anywhere in 0-105 degC (the printed closed-loop range, LM26-S slide 9. textbook B5), drawn uniformly per world from the counter RNG.
# the laser static error (+-20 GHz) and the per-ring offsets come from the config (realize).
# `laser_turn_on_s` > 0 ramps the lines on from zero (assumed).
def cold_start(*, ambient_c_range: Sequence[float] = JUNCTION_RANGE_C, laser_turn_on_s: float = 0.0,
               lines=None) -> generators.Scenario:
    lo, hi = float(ambient_c_range[0]), float(ambient_c_range[1])
    components = [generators.assembly_random_levels("thermal.t_base_k", interval_s=math.inf, dist="uniform", a=_c_to_k(lo),
                                      b=_c_to_k(hi), absolute=True, label="cold_ambient",
                                      stream="scenario_cold_start", provenance="printed", source="LM26-S",
                                      note="ambient uniform over 0-105 degC")]
    if laser_turn_on_s > 0:
        components.append(generators.assembly_linear_table("laser.line_enable", [0.0, laser_turn_on_s], [0.0, 1.0], absolute=True,
                                    elements=validation_element_indices(lines), label="laser_turn_on", stream="scenario_cold_start",
                                    provenance="assumed", note="laser turn-on ramp"))
    return generators.Scenario(name="cold_start", components=tuple(components),
                               reset=generators.ResetSpec(start="cold", heater_init="zero", factory_cal=False,
                                                          note="textbook B5: heaters at zero, no stored calibration"),
                               description=f"cold start, ambient uniform {lo}-{hi} degC")


# start from factory heater settings and give the controller its calibration table.
# use the supplied ambient as a default that a stacked temperature profile can replace.
# the default 25 degC is assumed because the factory temperature is not published.
def warm_start(*, ambient_c: float = 25.0) -> generators.Scenario:
    # a stacked soak or ambient profile replaces this default.
    return generators.Scenario(name="warm_start", defaults={"thermal.t_base_k": _c_to_k(ambient_c)},
                               reset=generators.ResetSpec(start="warm", heater_init="factory", factory_cal=True),
                               description=f"warm start at {ambient_c} degC",
                               provenance=({"item": "warm-start ambient", "value": ambient_c, "provenance": "assumed",
                                            "source": "", "note": "factory-calibration temperature not published"},))


# helpers

# degC -> K.
def _c_to_k(t_c: float) -> float:
    return float(t_c) + T0_K


# build an absolute piecewise-constant signal from edges and interval states.
# start with states[0].
# each edge switches to the next state.
# duplicate times represent a right-continuous jump.
# all edge times are seconds and must be nonnegative and nondecreasing.
def _state_pwl(signal: str, edges_s: Sequence[float], states: Sequence[float], *, label: str, elements=None,
               stream: str, provenance: str, source: str, note: str) -> generators.Component:
    if len(states) != len(edges_s) + 1:
        raise generators.ScenarioError("state machine needs len(states) == len(edges) + 1")
    edges = [float(x) for x in edges_s]
    if any(b < a for a, b in zip(edges, edges[1:])) or (edges and edges[0] < 0):
        raise generators.ScenarioError("state edges must be >= 0 and non-decreasing")
    times_s = [0.0]
    values = [float(states[0])]
    for i, edge_s in enumerate(edges):
        times_s += [edge_s, edge_s]
        values += [float(states[i]), float(states[i + 1])]
    if len(times_s) == 1:
        times_s, values = [0.0, 1.0], [values[0], values[0]]
    return generators.assembly_linear_table(signal, times_s, values, absolute=True, elements=elements, label=label, stream=stream,
                          provenance=provenance, source=source, note=note)
