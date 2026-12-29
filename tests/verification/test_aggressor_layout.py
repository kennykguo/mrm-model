"""Checks the two aggressor sites of the lightmatter_2026_eight_ring_transmitter layout: only the monitor-PD paths differ between them.

Read this first
---------------
The default site ``aggressor`` is at (0, -30) um. The stress site ``aggressor_pd_adjacent`` is its mirror image at
(0, 30) um. Both sites are 30 um from ring 0 and at the same distance from every ring. So these quantities are the
same on both sites, bit for bit:

- the thermal paths aggressor -> ring and aggressor -> heater resistor;
- the power calibration of the A1 and A2 aggressor scenarios;
- the ring trajectories in a closed-loop run.

Only the paths to the monitor photodiodes (PDs) differ. PD0 is 55 um from the default site and 5 um from the stress
site. The die temperature sensor is about 1 mm away, so it sees both sites alike.
"""
from __future__ import annotations

import warnings

import numpy as np
import pytest

from mrm import params
from mrm.scenarios import library


@pytest.fixture(scope="module")
def lightmatter_2026_eight_ring_transmitter():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        cfg = params.io_load_device("lightmatter_2026_eight_ring_transmitter")
        pp = params.assembly_device_worlds(cfg, 1, seeds=0, uncertainty="nominal", variation="off")
    return cfg, pp


def _lag_terms(sysm, src, obs):
    """Time constants (s) and residues (K/W) of the thermal-ROM lag terms from source ``src`` to observer ``obs``."""
    m = np.flatnonzero((sysm.lag_src == src) & (sysm.lag_obs == obs))
    return sysm.taus_s[:, m], sysm.res_k_per_w[:, m]


def test_lightmatter_2026_sites_and_provenance(lightmatter_2026_eight_ring_transmitter):
    cfg, _ = lightmatter_2026_eight_ring_transmitter
    sites = cfg.helper_device_value("layout.sites")
    assert (sites["aggressor"]["x_um"], sites["aggressor"]["y_um"], sites["aggressor"]["kind"]) == (0.0, -30.0,
                                                                                                    "aggressor")
    st = sites[library.AGGRESSOR_PD_ADJACENT_SITE]
    assert (st["x_um"], st["y_um"], st["kind"]) == (0.0, 30.0, "aggressor") and "stress" in st["note"]
    leaf = cfg.leaves["layout.sites"]
    assert leaf.provenance == "assumed"
    pd = np.asarray(cfg.helper_device_value("ring.thermal.pd_offset_um"), float)
    assert np.hypot(*(pd - (0.0, -30.0))) == pytest.approx(55.0)          # default site to ring 0's monitor PD
    assert np.hypot(*(pd - (0.0, 30.0))) == pytest.approx(5.0)            # stress site to ring 0's monitor PD


def test_ring_and_sensor_paths_are_identical_only_the_pd_paths_differ(lightmatter_2026_eight_ring_transmitter):
    _, pp = lightmatter_2026_eight_ring_transmitter
    sysm = pp.thermal.system
    names = [sysm.src_names[i] for i in sysm.aggressor_src]
    assert names == [library.AGGRESSOR_SITE, library.AGGRESSOR_PD_ADJACENT_SITE]
    a_def, a_pdj = (int(i) for i in sysm.aggressor_src)
    same = [*sysm.ring_obs, *sysm.heater_obs, *sysm.temp_obs]
    assert len(sysm.temp_obs) >= 1                                       # the die sensor (feedforward_pi reads it)
    for o in same:
        t1, r1 = _lag_terms(sysm, a_def, int(o))
        t2, r2 = _lag_terms(sysm, a_pdj, int(o))
        assert r1.size and np.array_equal(t1, t2) and np.array_equal(r1, r2), sysm.obs_names[int(o)]
    dc = [[float(_lag_terms(sysm, a, int(o))[1].sum()) for a in (a_def, a_pdj)] for o in sysm.pd_obs]
    assert dc[0][0] < 0.1 * dc[0][1]                                     # PD0: 55 um vs 5 um (interim site law)
    assert all(d[0] <= d[1] for d in dc)                                 # every PD is at least as far as before


def test_a1_rings_identical_on_both_sites_only_pd_differs(lightmatter_2026_eight_ring_transmitter):
    """Engine run of A1 near its hot cusp, 3 ms from a settled start, on each site.

    The calibrated aggressor power is the same on both sites. The ring detuning and temperatures are identical bit
    for bit. Only the PD temperatures differ."""
    runner = pytest.importorskip("mrm.sim.runner")
    from mrm.sim.metrics import RecordSpec
    cfg, pp = lightmatter_2026_eight_ring_transmitter
    rec = [RecordSpec("detuning_m", 10, "mean"), RecordSpec("t_ring_k", 10, "mean"), RecordSpec("t_pd_k", 10, "max")]
    out = {}
    for key, sc in (("default", library.assembly_nearby_heater_cycle(phase_s=0.0)),
                    ("stress", library.assembly_monitor_heater_cycle(phase_s=0.0))):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            r = runner.physics_run_scenario(pp, None, sc, duration_s=3e-3, cfg=cfg, heater_code="locked_steady_state", settle=True,
                           reset_protocol="branch_high", record=rec)
        cal = r.manifest_inputs["aggressor_calibration"]
        out[key] = ({k: np.asarray(v["value"]) for k, v in r.trace.items()},
                    float(np.max(next(iter(cal.values()))["peak_power_w"])))
    (tr_d, p_d), (tr_s, p_s) = out["default"], out["stress"]
    assert p_d == p_s > 0.1                                              # same calibrated power, W
    for k in ("detuning_m@10:mean", "t_ring_k@10:mean"):
        assert np.array_equal(tr_d[k], tr_s[k]), k
    pd0_d, pd0_s = tr_d["t_pd_k@10:max"][:, 0, 0], tr_s["t_pd_k@10:max"][:, 0, 0]
    assert np.max(pd0_s - pd0_d) > 100.0                                 # K: the stress site heats PD0 far more
