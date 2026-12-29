# Convert the neighboring heat source in a measurement into a device temperature rise.
from __future__ import annotations

from typing import Any
import numpy as np
from mrm.params.realization.properties import PlantParams
from mrm.plant import thermal
from mrm.plant.heat.system import ThermalSystem

from mrm.validation.measurements.inputs import ReplicaBlocked
from mrm.validation.measurements.static_ring import StaticRing


# Aggressor helpers (site, DC ratio, calibration, rises)
# Source index of the replicas' aggressor - the layout site named mrm.scenarios.library.AGGRESSOR_SITE (the default site of A1/A2) when the system has it, else the first aggressor site - None without one.
# lightmatter_2026_eight_ring_transmitter also has the stress site aggressor_pd_adjacent, which the replicas never drive.
def _helper_aggressor_src(
    sysm: ThermalSystem,  # sysm = layout (1) - source names and aggressor source indices of the thermal model - type ThermalSystem
) -> int | None:  # return = source (1) - thermal source index of the replicas' aggressor, or None when the system has none - type int | None
    # a thermal system without aggressor sources has no aggressor for the replicas.
    if not sysm.aggressor_src.size:
        return None
    from mrm.scenarios.library import AGGRESSOR_SITE
    # prefer the layout site named by AGGRESSOR_SITE, the default site of the A1 and A2 aggressors.
    for i in sysm.aggressor_src:
        # the named default site is the one the replicas drive.
        if str(sysm.src_names[int(i)]) == AGGRESSOR_SITE:
            return int(i)
    return int(sysm.aggressor_src[0])


# Name of the replicas' aggressor site in the thermal system (`_helper_aggressor_src`), None without one.
def _helper_aggressor_site(
    pp: PlantParams,  # pp = bank (mixed units) - realized device parameters whose thermal system names the sources - type PlantParams
) -> str | None:  # return = site (1) - name of the aggressor heat source, or None when the system has none - type str | None
    sysm = pp.thermal.system
    agg_src = _helper_aggressor_src(sysm)
    # a system without an aggressor source has no site name.
    return None if agg_src is None else str(sysm.src_names[agg_src])


# DC ratio (aggressor -> heater_resistor) / (aggressor -> ring_mode_weighted) for this ring.
# it says how much the heater resistor warms per kelvin of ring rise from the aggressor.
# None without an aggressor source.
def _physics_aggressor_heater_to_ring_ratio(
    pp: PlantParams,  # pp = bank (mixed units) - realized device parameters whose thermal system holds the aggressor - type PlantParams
    ring: StaticRing,  # ring = ring (mixed units) - selected world and ring with its cached DC thermal gains - type StaticRing
) -> float | None:  # return = ratio (1) - heater-resistor rise per kelvin of ring rise from the aggressor, or None without an aggressor - type float | None
    sysm = pp.thermal.system
    agg_src = _helper_aggressor_src(sysm)
    # without an aggressor source the ratio is undefined.
    if agg_src is None:
        return None
    # G is this world's DC thermal gain matrix in K/W, with observers as rows and sources as columns.
    G = ring.cache["dc"][ring.b]
    g_ring = float(G[sysm.ring_obs[ring.n], agg_src])
    g_heater = float(G[sysm.heater_obs[ring.n], agg_src])
    # divide the heater-resistor gain by the ring gain from the same source - a ring with no positive gain has no ratio.
    return g_heater / g_ring if g_ring > 0 else None


# the slide-10 (`a1`) or 808 degC/s (`a2`) aggressor of mrm.scenarios, calibrated on this plant's ROM.
# the calibration is the one the engine uses - the Foster responses aggressor -> victim ring, the model's R1 law, and (with `ring_t0='lock'`) the victim's lock temperature as the starting point of the resonance target.
# returns (scenario, CalibratedWaveform, site).
def _assembly_calibrated_aggressor(
    pp: PlantParams,  # pp = bank (mixed units) - realized device parameters whose thermal ROM calibrates the aggressor - type PlantParams
    *,
    which: str = "a1",  # which = aggressor (1) - a1 for the slide-10 aggressor, any other value for the 808 degC/s aggressor - type str scalar
    victim_ring: int = 0,  # victim_ring = ring (1) - index of the ring whose temperature the measurement represents - type int scalar
    referencing: str = "resonance",  # referencing = reference (1) - resonance or temperature referencing of the printed trace - type str scalar
    waveform: str | None = None,  # waveform = family (1) - A1 waveform family, or None for rectified_sine - type str | None
    reading: str | None = None,  # reading = interpretation (1) - A2 reading of the printed rate, or None for symmetric_triangle - type str | None
    ring_t0: str = "lock",  # ring_t0 = start (1) - lock starts the resonance target at the victim's lock temperature - type str scalar
) -> tuple[
    Any,  # return[0] = scenario (mixed units) - calibrated experiment with heater powers in place of target curves - type Scenario
    Any,  # return[1] = waveform (W) - fitted aggressor power, thermal response assumptions and remaining error at this site - type CalibratedWaveform
    str,  # return[2] = site (1) - name of the aggressor heat source in the thermal system - type str scalar
]:
    from mrm.scenarios import assembly_calibrated_scenario, assembly_heater_responses, library
    site = _helper_aggressor_site(pp)
    # the replica needs an aggressor site in the thermal system.
    if site is None:
        raise ReplicaBlocked("the plant has no aggressor site in its thermal system")
    # a1 selects the slide-10 aggressor.
    if which == "a1":
        scenario = library.assembly_nearby_heater_cycle(site=site, victim_ring=victim_ring, referencing=referencing,
                                                waveform=waveform or "rectified_sine")
    else:
        # any other value selects the 808 degC/s aggressor.
        scenario = library.assembly_periodic_heater_ramp(site=site, victim_ring=victim_ring, referencing=referencing,
                                            reading=reading or "symmetric_triangle")
    pp_thermal = pp.thermal
    # the calibration uses the model's R1 law - the victim's slope, the slope curvature and their reference temperature.
    model = {"s0_m_per_k": np.asarray(pp_thermal.dlambda_dt_s0_m_per_k)[:, victim_ring],
             "beta_per_k": np.asarray(pp_thermal.dlambda_dt_beta_per_k)[:, 0],
             "t_ref_k": np.asarray(pp_thermal.dlambda_dt_t0_k)[:, 0]}
    # with ring_t0='lock' the victim's lock temperature is the starting point of the resonance target.
    if ring_t0 == "lock":
        model["ring_t0_k"] = np.asarray(pp_thermal.t_ring_lock_k)[:, victim_ring]
    # the Foster responses from the aggressor site to the victim ring.
    response = assembly_heater_responses(pp_thermal.system, victim_ring=victim_ring, site=site)
    calibrated, waveforms = assembly_calibrated_scenario(scenario, {site: response}, model=model)
    return (
        calibrated,
        waveforms[site],
        site,
    )


# simulate aggressor temperature rise at all ring and heater-resistor observers in K.
# drive the full thermal system with calibrated waveform cw for n_periods periods.
# use first-order hold
# for the thermal solve.
# return the last period, with t = 0 at the target cusp.
# t_s has shape (n_samples,) in s.
# ring and heater each have shape (n_samples, B, N) in K.
# axes - B = simulated worlds, N = rings.
def _physics_aggressor_rises(
    pp: PlantParams,  # pp = bank (mixed units) - realized device parameters whose thermal system is simulated - type PlantParams
    cw: Any,  # cw = waveform (W) - calibrated aggressor power with its period - type CalibratedWaveform
    *,
    n_periods: int = 4,  # n_periods = periods (1) - aggressor periods simulated, of which the last is returned - type int scalar
    n_samples: int = 256,  # n_samples = samples (1) - samples returned over the last period - type int scalar
) -> dict:  # return = rises (mixed units) - t_s (s) shape (n_samples,), ring and heater rises (K) shape (n_samples, B, N) - type dict
    sysm = pp.thermal.system
    period = float(cw.period_s)
    # simulate at twice the returned sample rate - the returned trace keeps every other sample.
    step_s = period / (2 * n_samples)
    # t is the simulation time in s over n_periods periods, including both end points.
    t = np.arange(0, n_periods * 2 * n_samples + 1) * step_s
    power_w = np.zeros((t.size, pp.batch, sysm.helper_source_count))
    agg_src = _helper_aggressor_src(sysm)
    # drive only the aggressor source of each world with the calibrated power.
    for b in range(pp.batch):
        # a waveform fitted for one world is shared by every world.
        power_w[:, b, agg_src] = cw.physics_knot_power_at_time(t, b=b if cw.power_w.shape[0] > 1 else 0)
    # first-order hold interpolates power linearly between samples - a zero base temperature returns rises.
    obs_k = thermal.physics_simulate_temperature_history(sysm, power_w, step_s, hold="foh", t_base_k=0.0)
    last_period = obs_k[-(2 * n_samples + 1):-1:2]                       # one period, every other sample
    # shift time so the returned period starts at t = 0, the target cusp.
    return {"t_s": t[-(2 * n_samples + 1):-1:2] - (n_periods - 1) * period,
            "ring": last_period[:, :, sysm.ring_obs], "heater": last_period[:, :, sysm.heater_obs]}
