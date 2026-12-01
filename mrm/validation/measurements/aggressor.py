# Convert the neighboring heat source in a measurement into a device temperature rise.
from __future__ import annotations

import warnings
import numpy as np
from mrm.plant import thermal

from mrm.validation.measurements.inputs import ReplicaBlocked
from mrm.validation.measurements.static_ring import StaticRing


# Aggressor helpers (site, DC ratio, calibration, rises)
# Source index of the replicas' aggressor - the layout site named mrm.scenarios.library.AGGRESSOR_SITE (the default site of A1/A2) when the system has it, else the first aggressor site - None without one.
# g26 also has the stress site aggressor_pd_adjacent, which the replicas never drive.
def _helper_aggressor_src(sysm) -> int | None:
    if not sysm.aggressor_src.size:
        return None
    from mrm.scenarios.library import AGGRESSOR_SITE
    for i in sysm.aggressor_src:
        if str(sysm.src_names[int(i)]) == AGGRESSOR_SITE:
            return int(i)
    return int(sysm.aggressor_src[0])


# Name of the replicas' aggressor site in the thermal system (`_helper_aggressor_src`), None without one.
def _helper_aggressor_site(pp) -> str | None:
    sysm = pp.thermal.system
    agg_src = _helper_aggressor_src(sysm)
    return None if agg_src is None else str(sysm.src_names[agg_src])


# DC ratio (aggressor -> heater_resistor) / (aggressor -> ring_mode_weighted) for this ring.
# it says how much the heater resistor warms per kelvin of ring rise from the aggressor.
# None without an aggressor source.
def _physics_aggressor_heater_to_ring_ratio(
    pp,
    ring: StaticRing,
) -> float | None:
    sysm = pp.thermal.system
    agg_src = _helper_aggressor_src(sysm)
    if agg_src is None:
        return None
    G = ring.cache["dc"][ring.b]
    g_ring = float(G[sysm.ring_obs[ring.n], agg_src])
    g_heater = float(G[sysm.heater_obs[ring.n], agg_src])
    return g_heater / g_ring if g_ring > 0 else None


# the slide-10 (`a1`) or 808 degC/s (`a2`) aggressor of mrm.scenarios, calibrated on this plant's ROM.
# the calibration is the one the engine uses - the Foster responses aggressor -> victim ring, the model's R1 law, and (with `ring_t0='lock'`) the victim's lock temperature as the starting point of the resonance target.
# returns (scenario, CalibratedWaveform, site).
def _assembly_calibrated_aggressor(
    pp,
    *,
    which: str = "a1",
    victim_ring: int = 0,
    referencing: str = "resonance",
    waveform: str | None = None,
    reading: str | None = None,
    ring_t0: str = "lock",
):
    from mrm.scenarios import assembly_calibrated_scenario, assembly_heater_responses, library
    site = _helper_aggressor_site(pp)
    if site is None:
        raise ReplicaBlocked("the plant has no aggressor site in its thermal system")
    if which == "a1":
        scenario = library.assembly_a1_slide10_aggressor(site=site, victim_ring=victim_ring, referencing=referencing,
                                                waveform=waveform or "rectified_sine")
    else:
        scenario = library.assembly_a2_808_aggressor(site=site, victim_ring=victim_ring, referencing=referencing,
                                            reading=reading or "symmetric_triangle")
    pp_thermal = pp.thermal
    model = {"s0_m_per_k": np.asarray(pp_thermal.dlambda_dt_s0_m_per_k)[:, victim_ring],
             "beta_per_k": np.asarray(pp_thermal.dlambda_dt_beta_per_k)[:, 0],
             "t_ref_k": np.asarray(pp_thermal.dlambda_dt_t0_k)[:, 0]}
    if ring_t0 == "lock":
        model["ring_t0_k"] = np.asarray(pp_thermal.t_ring_lock_k)[:, victim_ring]
    response = assembly_heater_responses(pp_thermal.system, victim_ring=victim_ring, site=site)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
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
def _physics_aggressor_rises(
    pp,
    cw,
    *,
    n_periods: int = 4,
    n_samples: int = 256,
) -> dict:
    sysm = pp.thermal.system
    period = float(cw.period_s)
    step_s = period / (2 * n_samples)
    t = np.arange(0, n_periods * 2 * n_samples + 1) * step_s
    power_w = np.zeros((t.size, pp.batch, sysm.helper_source_count))
    agg_src = _helper_aggressor_src(sysm)
    for b in range(pp.batch):
        power_w[:, b, agg_src] = cw.physics_knot_power_at_time(t, b=b if cw.power_w.shape[0] > 1 else 0)
    obs_k = thermal.physics_simulate_temperature_history(sysm, power_w, step_s, hold="foh", t_base_k=0.0)
    last_period = obs_k[-(2 * n_samples + 1):-1:2]                       # one period, every other sample
    return {"t_s": t[-(2 * n_samples + 1):-1:2] - (n_periods - 1) * period,
            "ring": last_period[:, :, sysm.ring_obs], "heater": last_period[:, :, sysm.heater_obs]}
