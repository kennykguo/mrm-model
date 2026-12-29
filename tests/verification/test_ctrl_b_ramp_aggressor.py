"""Checks ramp acquisition with the red-side lock under the lightmatter_2026_eight_ring_transmitter on-die aggressors (scenarios periodic heater ramp and nearby heater cycle); slow.

Read this first
---------------
The aggressor is a power source in the thermal model; its target is stated in resonance units at the victim ring.
Ring 0 (the victim of the lightmatter_2026_eight_ring_transmitter aggressor site) is acquired on a line with enough heater headroom (Lightmatter patent
PAT-1 [0050]: bias the ring above the hottest chip temperature, so that the heater can back off):

- line 4, one order down (8.74 nm of tuning), for the full periodic heater ramp cycle and for nearby heater cycle (about 101 K, 7 nm, under resonance
  referencing);
- line 0 (7.6 nm) for the first 12 ms of periodic heater ramp.

On line 0 the heater's share of ring 0's lock temperature (14.2 mW x 5.70 K/mW = 80.8 K at lightmatter_2026_eight_ring_transmitter nominal) equals periodic heater ramp's
80.8 K rise. So at the periodic heater ramp peak the heater reaches code 0 (test_a2_full_cycle_engine[line0] is an xfail). The search
window comes from the nominal design, as the knowledge grants it: w = offset / (dlambda/dw) with the heater droop,
+-0.035.

Layout: the lightmatter_2026_eight_ring_transmitter default aggressor site is (0, -30 um), 55 um from ring 0's monitor PD at its default offset
(0, 25 um). So the controller claims below hold for the default layout. The STRESS scenario
monitor_heater_ramp puts the site at (0, 30 um), 5 um from that PD (not a realistic layout). The interim
thermal model then heats PD0 six times more than the ring (100 mW: +205 K at the PD, +34 K at the ring). The PD
observer passes 300 degC after ~25 ms of periodic heater ramp, and its Arrhenius dark current reaches ~10 uA, half the lock current:
any monitor lock is dragged off the line. :func:`test_monitor_heater_ramp_stress_dark_current` documents this outcome.

Reported (printed): lock error during the aggressor (deviation from the steady detuning, pm), heater range used.
"""
from __future__ import annotations

import dataclasses
import warnings

import numpy as np
import pytest

from mrm.control.baselines.bitstat_lock import BitStatLock
from mrm.control.baselines.ramp_acquire import RampAcquire, ST_LOCK
from mrm.scenarios import library

from test_ctrl_b_plant import CtrlBPlant, excursions, load_lightmatter_2026, make_spec, realize, run_closed_loop

pytestmark = pytest.mark.slow
KNOW = ["line_grid", "ring_to_line", "heater_nominal", "optics_nominal", "dlambda_dt_nominal"]
T_ON = 3e-3


def _window(ctrl_spec, offset_nm=None, jump_nm=0.5):
    """Search window of the target resonance from the nominal design (heater_nominal + optics_nominal knowledge):
    the up-sweep meets the resonance ``jump_nm`` before the line (the cold-branch fold of the self-heating jump,
    ~0.4-0.6 nm at lightmatter_2026_eight_ring_transmitter nominal), at drive w with w P_fs = P (1 + y P) (heater droop), +-0.035."""
    from mrm.control.calibration import assembly_nominal_design
    d = assembly_nominal_design(ctrl_spec)
    off = (d.offset_m if offset_nm is None else offset_nm * 1e-9) - jump_nm * 1e-9
    w0 = off / d.physics_tuning_m_per_w_drive                  # ideal law, no droop
    w_pred = w0 * (1.0 + d.y_per_w * d.physics_p_drive_fs_w * w0)
    return max(w_pred - 0.035, 0.0), w_pred + 0.035


def _engine(ctrl, cfg, scenario, duration_s, record):
    runner = pytest.importorskip("mrm.sim.runner")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return runner.physics_run_scenario(cfg, controller=ctrl, scenario=scenario, duration_s=duration_s, batch=1,
                          uncertainty="nominal", variation="off", record=record, reset_protocol="branch_low")


def _env(trace, stat):
    return [v for k, v in trace.items() if k.startswith("detuning_m") and k.endswith(stat)][0]


def test_a2_reference_plant():
    """periodic heater ramp on the reference plant: the aggressor (calibrated, delayed to start after the lock) ramps 1616 degC/s for
    12 ms."""
    cfg = load_lightmatter_2026(knowledge=KNOW)
    pp = realize(cfg, 1, nominal=True)
    spec = make_spec(cfg, 1)
    lo, hi = _window(spec)
    plant = CtrlBPlant(pp, cfg, spec, scenario=library.assembly_periodic_heater_ramp(), aggressor_delay_s=T_ON)
    ctrl = RampAcquire(rings=[0], w_start=max(lo - 0.04, 0.0), w_lo=lo, w_hi=hi)
    rec, val = run_closed_loop(plant, ctrl, int((T_ON + 12e-3) / spec.tick_s), record_every=2)
    assert plant.truth()["nearest_line"][0, 0] == 0
    d = rec.det_m[:, 0, 0] * 1e12
    ref = float(np.mean(d[(rec.ticks > T_ON * 1e6 - 600) & (rec.ticks < T_ON * 1e6)]))
    e = d[rec.ticks >= T_ON * 1e6] - ref
    st = np.array([t["state"][0, 0] for t in rec.telemetry])
    codes = rec.heater[rec.ticks >= T_ON * 1e6, 0, 0]
    print(f"\nA2 reference plant: lock detuning {ref:.1f} pm; during 12 ms of the 1616 degC/s ramp: error rms "
          f"{np.sqrt(np.mean(e ** 2)):.2f} pm, max {np.max(np.abs(e)):.2f} pm, excursions {excursions(e, 5, 1)}; "
          f"heater code {codes.max()} -> {codes.min()}")
    assert np.all(st[np.array(rec.edge_ticks) >= T_ON * 1e6] == ST_LOCK)
    assert np.max(np.abs(e)) < 10.0


A2_LINE0_XFAIL = ("heater authority, not the lock: on line 0 the heater's share of ring 0's lock temperature "
                  "(80.8 K at lightmatter_2026_eight_ring_transmitter nominal) equals periodic heater ramp's 80.8 K rise, so the heater reaches code 0 at the periodic heater ramp peak and "
                  "the ring is dragged ~170 pm (with Z_heater->ring at the P_FSR line, the secant beta and "
                  "heater_self_ratio 1.132; with any one of these changed the heater keeps 4600-7400 codes); the "
                  "periodic heater ramp acceptance fails the same way (docs/results/KNOWN-LIMITATIONS.md)")


@pytest.mark.parametrize("line", [4, pytest.param(0, marks=pytest.mark.xfail(strict=False, reason=A2_LINE0_XFAIL))],
                         ids=["line4", "line0"])
def test_a2_full_cycle_engine(line):
    """periodic heater ramp through one full 100 ms cycle on the engine (rise and fall at 1616 degC/s, the reversal at the top). Ring 0
    on line 4 (8.74 nm of tuning, declared through tx.assignment so the engine's Truth refers to that line), as the
    nearby heater cycle test; line 0 (7.6 nm) has no heater headroom at the periodic heater ramp peak (module docstring)."""
    if line == 4:
        from test_ctrl_b_engine import WithAssignment
        cfg = load_lightmatter_2026(overrides=["controller_interface.bind.tx.assignment=controller"], knowledge=KNOW)
        spec = make_spec(cfg, 1)
        lo, hi = _window(spec, offset_nm=8.74)
    else:
        cfg = load_lightmatter_2026(knowledge=KNOW)
        spec = make_spec(cfg, 1)
        lo, hi = _window(spec)
    ctrl = RampAcquire(rings=[0], w_start=max(lo - 0.04, 0.0), w_lo=lo, w_hi=hi)
    run_ctrl = WithAssignment(ctrl, [4, 1, 2, 3, 4, 5, 6, 7]) if line == 4 else ctrl
    res = _engine(run_ctrl, cfg, library.assembly_periodic_heater_ramp(), 110e-3,
                  [("detuning_m", 100, "mean"), ("detuning_m", 100, "max"), ("detuning_m", 100, "min"),
                   ("heater_code", 100, "min")])
    mean, mx, mn = (_env(res.trace, s)["value"][:, 0, 0] * 1e12 for s in ("mean", "max", "min"))
    t = _env(res.trace, "mean")["t_s"]
    after = t > 5e-3
    ref = float(np.median(mean[after]))
    dev = max(float(np.max(mx[after]) - ref), float(ref - np.min(mn[after])))
    codes = [v for k, v in res.trace.items() if k.startswith("heater_code")][0]["value"][:, 0, 0]
    print(f"\nA2 engine, line {line}, 110 ms: lock detuning median {ref:.1f} pm, max deviation {dev:.2f} pm, "
          f"heater code min {codes[after].min():.0f}, state {ctrl.fsm.state[0, 0]}, wall {res.wall_s:.0f} s")
    assert ctrl.fsm.state[0, 0] == ST_LOCK
    assert dev < 10.0


@pytest.mark.parametrize("which", ["ramp", "bitstat"])
def test_a1_through_the_cusp_engine(which):
    """nearby heater cycle (slide 10: T = 113.6 - 88.5 |sin(pi t / 130.7 ms)| degC at the victim, 2127 degC/s at the cusp), in its
    calibrated periodic form with the phase put 2 ms before the minimum (the acquisition happens where the slope is
    small), then the whole rising half-cycle (the slope grows to 2127 degC/s) and 8 ms past the cusp, where the
    slope reverses in one tick. Ring 0 on line 4 (8.74 nm of headroom), declared through tx.assignment so the
    engine's Truth refers to that line. ``bitstat``: the bit-statistics lock (same acquisition and inner loop, its
    set-point from the eye statistics)."""
    runner = pytest.importorskip("mrm.sim.runner")
    from mrm.plant.plant import assembly_plant_heater_inputs
    from test_ctrl_b_engine import WithAssignment
    cfg = load_lightmatter_2026(overrides=["controller_interface.bind.tx.assignment=controller"], knowledge=KNOW)
    spec = make_spec(cfg, 1)
    _, pp, _ = runner.assembly_run_inputs(cfg, batch=1, uncertainty="nominal", variation="off")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        csc, _ = assembly_plant_heater_inputs(library.assembly_nearby_heater_cycle(), pp)
    period = csc.aggressors[0].power[0].period_s
    t_min = 2e-3
    aggs = tuple(dataclasses.replace(a, power=tuple(dataclasses.replace(c, phase_s=period / 2 - t_min)
                                                    for c in a.power)) for a in csc.aggressors)
    csc = dataclasses.replace(csc, aggressors=aggs)
    lo, hi = _window(spec, offset_nm=8.74)
    cls = RampAcquire if which == "ramp" else BitStatLock
    ctrl = cls(rings=[0], w_start=max(lo - 0.04, 0.0), w_lo=lo, w_hi=hi)
    wrapped = WithAssignment(ctrl, [4, 1, 2, 3, 4, 5, 6, 7])
    dur = t_min + period / 2 + 8e-3
    res = _engine(wrapped, cfg, csc, dur, [("detuning_m", 100, "mean"), ("detuning_m", 100, "max"),
                                           ("detuning_m", 100, "min")])
    mean, mx, mn = (_env(res.trace, s)["value"][:, 0, 0] * 1e12 for s in ("mean", "max", "min"))
    t = _env(res.trace, "mean")["t_s"]
    after = t > 4e-3
    ref = float(np.median(mean[after]))
    dev = max(float(np.max(mx[after]) - ref), float(ref - np.min(mn[after])))
    cusp = (t > t_min + period / 2 - 5e-3) & (t < t_min + period / 2 + 5e-3)
    dev_cusp = max(float(np.max(mx[cusp]) - ref), float(ref - np.min(mn[cusp])))
    print(f"\nA1 engine through the cusp ({which}): lock detuning median {ref:.1f} pm, max deviation {dev:.2f} pm "
          f"(within 5 ms of the cusp {dev_cusp:.2f} pm), state {ctrl.fsm.state[0, 0]}, wall {res.wall_s:.0f} s")
    assert ctrl.fsm.state[0, 0] == ST_LOCK
    assert dev < 30.0


@pytest.mark.xfail(strict=False, reason="stress scenario (not a realistic layout): the aggressor site "
                   "aggressor_pd_adjacent is 5 um from monitor PD0; the PD observer passes "
                   "300 degC under periodic heater ramp and its dark current drags any monitor lock off")
def test_monitor_heater_ramp_stress_dark_current():
    """periodic heater ramp in the STRESS scenario monitor_heater_ramp (the site 5 um from PD0): the
    lock is expected to fail (xfail) through the PD dark current, not through the rings' heat, which equals periodic heater ramp's."""
    cfg = load_lightmatter_2026(knowledge=KNOW)
    spec = make_spec(cfg, 1)
    lo, hi = _window(spec)
    ctrl = RampAcquire(rings=[0], w_start=max(lo - 0.04, 0.0), w_lo=lo, w_hi=hi)
    res = _engine(ctrl, cfg, library.assembly_monitor_heater_ramp(), 45e-3,
                  [("detuning_m", 100, "mean"), ("t_pd_k", 100, "max")])
    mean = _env(res.trace, "mean")["value"][:, 0, 0] * 1e12
    t_pd = [v for k, v in res.trace.items() if k.startswith("t_pd_k")][0]["value"][:, 0, 0] - 273.15
    print(f"\nA2 stress (site 5 um from PD0): PD0 up to {t_pd.max():.0f} degC; detuning {mean[50]:.0f} -> "
          f"{mean[-1]:.0f} pm")
    assert ctrl.fsm.state[0, 0] == ST_LOCK and abs(mean[-1] - mean[50]) < 20.0
