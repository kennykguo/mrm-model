"""Checks the WDM bank supervisor (mrm/control/baselines/wdm_supervisor.py), closed loop on the lightmatter_2026_eight_ring_transmitter reference plant,
and the planning logic in fast unit tests.

Read this first
---------------
The supervisor handles WDM acquisition and arbitration for the whole bank: it maps every ring's resonances on a cold
start, labels which laser line each resonance is, assigns a line to every ring and then acquires the rings one by
one. The lightmatter_2026_eight_ring_transmitter cold-ring hazard is present in the run: at turn-on, Truth shows most rings sitting on a foreign line.
The supervisor must end with every ring on its declared line, flag the captured rings and keep the die supply within
its limit.

The slower variants (barrel shift under a tight supply, warm start from the factory table, a sampled world) are in
test_ctrl_b_wdm_slow.py.
"""
from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
import pytest

from mrm.control import registry
from mrm.control.api import validation_telemetry
from mrm.control.baselines.ramp_acquire import ST_LOCK
from mrm.control.baselines.wdm_supervisor import PH_TRACK, WdmSupervisor
from mrm.control.calibration import helper_code_from_drive, physics_heater_current_a
from mrm.plant import electrical

from test_ctrl_b_plant import CtrlBPlant, load_lightmatter_2026, make_spec, realize, run_closed_loop
from test_ctrl_b_ramp import steady_metrics

KNOW = ["line_grid", "ring_to_line", "heater_nominal", "optics_nominal", "dlambda_dt_nominal"]
N_TICKS = 20000


@pytest.fixture(scope="module")
def cold_run():
    cfg = load_lightmatter_2026(knowledge=KNOW)
    pp = realize(cfg, 1, nominal=True)
    spec = make_spec(cfg, 1)
    plant = CtrlBPlant(pp, cfg, spec)
    # Truth at turn-on (before any heating): which line each ring sits on
    for k in range(60):
        plant.tick(k)
    t0 = plant.truth()
    plant = CtrlBPlant(pp, cfg, spec)
    ctrl = WdmSupervisor()
    flags = []
    orig_tick = plant.tick

    def tick(k, cmd=None):
        out = orig_tick(k, cmd)
        flags.append(int(np.any(out["heater"].flags & electrical.FLAG_SUPPLY)))
        return out
    plant.tick = tick
    rec, val = run_closed_loop(plant, ctrl, N_TICKS, record_every=5)
    return plant, ctrl, rec, val, t0, np.array(flags)


def test_registered(cold_run):
    plant, ctrl, rec, val, _, _ = cold_run
    c = registry.assembly_controller("wdm_supervisor", {"policy": "fixed", "map_w_max": 0.8})
    assert isinstance(c, WdmSupervisor) and c.params.map_w_max == 0.8
    validation_telemetry(ctrl.telemetry(), plant.spec)


def test_hazard_present_at_turn_on(cold_run):
    """Truth at laser turn-on, heaters at 0: rings sit on lines that are not theirs (lightmatter_2026_eight_ring_transmitter nominal: n + 3)."""
    _, ctrl, _, _, t0, _ = cold_run
    near, det = t0["nearest_line"][0], t0["nearest_det_m"][0]
    captured = np.abs(det) < 0.35e-9                    # within ~1 FWHM of a line, self-heated onto it
    foreign = captured & (near != np.arange(near.size))
    print(f"\nturn-on: nearest lines {near.tolist()}, detuning {np.round(det * 1e12).astype(int).tolist()} pm")
    assert foreign.sum() >= 5
    # the supervisor flags them from its own map (monitor high at w = 0, then falling)
    flagged = ctrl.captured[0]
    assert np.sum(flagged & captured) >= foreign.sum() - 1


def test_cold_start_locks_every_ring_on_its_line(cold_run):
    plant, ctrl, rec, val, _, flags = cold_run
    f = ctrl.fsm
    assert ctrl.phase[0] == PH_TRACK
    assert np.all(f.state[0] == ST_LOCK), f.state
    assert np.all(ctrl.map_ok[0]), ctrl.map_ok
    t = plant.truth()
    want = np.arange(plant.N)                           # lightmatter_2026_eight_ring_transmitter: fixed identity map (tx.assignment bound to the scenario)
    np.testing.assert_array_equal(ctrl.assigned[0], want)
    np.testing.assert_array_equal(t["nearest_line"][0], want)
    assert not np.any(ctrl.wrong[0]) and not np.any(ctrl.supply_limited[0])
    # the plant's supply limit was never hit (at its limit the plant clips and flags)
    assert flags.sum() == 0
    # the nominal heater model (heater_nominal knowledge) predicts the real heater power within 3 %
    p_est = rec.telemetry[-1]["p_est_mw"][0]
    np.testing.assert_allclose(p_est, plant.u_heater[0] * 1e3, rtol=0.03)
    # per-ring lock metrics after the last acquisition
    edges = np.array(rec.edge_ticks)
    ph = np.array([tt["phase"][0, 0] for tt in rec.telemetry])
    t_track = int(edges[np.flatnonzero(ph == PH_TRACK)[0]])
    d = rec.det_m[:, 0, :] * 1e12
    rows = []
    late = rec.ticks > t_track
    for n in range(plant.N):
        m = steady_metrics(d[late, n], rec.ticks[late], t_from=t_track + 300)
        rows.append(m)
        assert m["rms_pm"] < 1.0 and m["excursions"] == 0, (n, m)
    pen, _ = plant.oma_penalty_db()
    print(f"\ncold start: map done, all rings in TRACK at {t_track * 1e-3:.2f} ms; total heater "
          f"{plant.u_heater[0].sum() * 1e3:.1f} mW")
    for n, m in enumerate(rows):
        print(f"  ring {n}: line {t['nearest_line'][0, n]}, detuning {m['d_ss_pm']:.1f} pm, jitter rms "
              f"{m['rms_pm']:.3f} pm, max {m['max_pm']:.2f} pm, OMA penalty {pen[0, n]:.2f} dB")


# -------------------------------------------------------------------------------- planning logic (fast, synthetic maps)

def _supervisor_with_maps(spec, policy, supply_a=None, bound=True, w0=0.06):
    """A supervisor whose maps are set by hand: ring n meets line (n + 3 + j) mod 8 at w = w0 + 0.04 j (w0 above the
    supervisor's headroom floor w_min_target unless a test asks otherwise)."""
    ctrl = WdmSupervisor(policy=policy)
    ctrl.reset(spec)
    N, L = spec.n_rings, spec.n_lines
    for n in range(N):
        order = [(n + 3 + j) % L for j in range(L)]                 # line n + 3 first, then n + 4, ...
        w = w0 + 0.04 * np.arange(L)
        ctrl.events[0][n] = w
        ctrl.labels[0][n] = np.array(order)
        ctrl.ev_floor_w[0][n] = w - 0.02
        ctrl.ev_height[0][n] = np.full(L, 30000.0)
    if supply_a is not None:
        import dataclasses
        ctrl.d = dataclasses.replace(ctrl.d, supply_current_max_a=supply_a)
    return ctrl


def test_plan_fixed_cyclic_any():
    cfg = load_lightmatter_2026(overrides=["controller_interface.bind.tx.assignment=controller"], knowledge=KNOW)
    spec = make_spec(cfg, 1)
    # fixed: the declared identity, whatever it costs
    c = _supervisor_with_maps(spec, "fixed")
    c._helper_plan_line_assignment(0)
    np.testing.assert_array_equal(c.target_line[0], np.arange(8))
    # cyclic with plenty of supply: the declared map (shift 0) is kept
    c = _supervisor_with_maps(spec, "cyclic")
    c._helper_plan_line_assignment(0)
    assert c.shift[0] == 0
    # cyclic with a tight supply: a barrel shift (patent PAT-1) that fits; every ring moves by the same channel count
    c = _supervisor_with_maps(spec, "cyclic", supply_a=0.08)
    c._helper_plan_line_assignment(0)
    s = int(c.shift[0])
    assert s != 0
    np.testing.assert_array_equal(c.target_line[0], (np.arange(8) + s) % 8)
    w = np.array([c.events[0][n][c.target_ev[0, n]] for n in range(8)])
    codes = helper_code_from_drive(w + 2 * c.dw_acq, c.fsm.code_max, c.fsm.q)
    assert physics_heater_current_a(codes, c.d).sum() <= 0.95 * 0.08
    # any: minimum total drive (here every ring takes its first resonance, line n + 3)
    c = _supervisor_with_maps(spec, "any")
    c._helper_plan_line_assignment(0)
    np.testing.assert_array_equal(c.target_line[0], (np.arange(8) + 3) % 8)
    # optional headroom floor (PAT-1 [0050]): a resonance below w_min_target is never a target; with one resonance
    # per line in these maps, a first resonance at w = 0.02 leaves line n + 3 without a target, so 'any' takes n + 4
    c = _supervisor_with_maps(spec, "any", w0=0.02)
    assert c.w_min_target == 0.0                    # off by default: under a tight supply w ~ 0 is the cheapest map
    c.params.w_min_target = c.w_min_target = 0.045
    c._helper_plan_line_assignment(0)
    np.testing.assert_array_equal(c.target_line[0], (np.arange(8) + 4) % 8)
    assert c._helper_target_index(0, 0, 3) == -1 and c._helper_target_index(0, 0, 3, w_min=0.0) == 0


def test_online_barrel_shift_logic():
    """The online step of Lightmatter patent PAT-1 in TRACK (synthetic map, no plant). When the locked bank's
    estimated supply stays above the budget for excess_steps steps, the cyclic policy moves every ring to the next
    bluer line (line + 1, the resonance just below its present drive in map coordinates). It then re-acquires ring
    by ring, each window shifted by that ring's own drift since its acquisition."""
    from mrm.control.baselines.wdm_supervisor import PH_ACQUIRE
    cfg = load_lightmatter_2026(overrides=["controller_interface.bind.tx.assignment=controller"], knowledge=KNOW)
    spec = make_spec(cfg, 1)
    from mrm.control.calibration import physics_predicted_crossing_pattern
    c = WdmSupervisor(policy="cyclic")
    c.reset(spec)
    grid = np.array(spec.line_grid_hz)
    for n in range(8):                                       # the lightmatter_2026_eight_ring_transmitter heating order: line n + 3 first, 9 crossings
        v, lines, _ = physics_predicted_crossing_pattern(grid, 1.8e12, (n + 3) % 8, 9)
        c.events[0][n] = 0.02 + 0.35 * v
        c.labels[0][n] = lines
        c.ev_floor_w[0][n] = c.events[0][n] - 0.02
        c.ev_height[0][n] = np.full(9, 30000.0)
    c._helper_plan_line_assignment(0)
    assert c.shift[0] == 0
    f = c.fsm
    w_lock = np.array([c.events[0][n][c.target_ev[0, n]] for n in range(8)]) + 0.005
    c.w_lock0[0] = w_lock                                   # acquired (map coordinates)
    drift = 0.05                                            # the chip cooled: every ring now needs more drive
    f.w[0] = w_lock + drift
    f.code[0] = helper_code_from_drive(f.w[0], f.code_max, f.q)
    f.state[0] = ST_LOCK
    c.phase[0] = PH_TRACK
    import dataclasses
    c.d = dataclasses.replace(c.d, supply_current_max_a=0.9 * float(physics_heater_current_a(f.code[0], c.d).sum()))
    for _ in range(c.params.excess_steps):
        c._helper_track_step(0)
    assert c.shift[0] == 1 and c.phase[0] == PH_ACQUIRE and c.retarget[0]
    np.testing.assert_array_equal(c.target_line[0], (np.arange(8) + 1) % 8)
    for n in range(8):
        w = c.events[0][n]
        k = int(c.target_ev[0, n])
        assert c.labels[0][n][k] == (n + 1) % 8 and w[k] < w_lock[n]          # one line bluer: less drive
    # the first ring's new window carries its own drift
    c._helper_start_ring_search(0, 0)
    k = int(c.target_ev[0, 0])
    assert c.drift_used[0, 0] == pytest.approx(drift)
    assert f.w_lo[0, 0] < c.events[0][0][k] + drift < f.w_hi[0, 0]


def test_policy_falls_back_to_fixed_without_the_binding():
    """lightmatter_2026_eight_ring_transmitter binds tx.assignment to the scenario: the supervisor may not remap, whatever its params."""
    cfg = load_lightmatter_2026(knowledge=KNOW)
    spec = make_spec(cfg, 1)
    c = WdmSupervisor(policy="cyclic")
    c.reset(spec)
    assert c.policy == "fixed" and not c.bound_assignment
    cfg = load_lightmatter_2026(overrides=["controller_interface.bind.tx.assignment=controller"], knowledge=KNOW)
    c.reset(make_spec(cfg, 1))
    assert c.policy == "cyclic" and c.bound_assignment


def test_controllers_b_do_not_import_truth():
    """Truth isolation for the group-B controller files: no import of the plant, realize, the simulation engine or the
    validation oracle."""
    root = Path(__file__).resolve().parents[2] / "mrm" / "control"
    files = [root / "calibration.py"] + [root / "baselines" / f for f in
                                         ("ramp_acquire.py", "wdm_supervisor.py", "bitstat_lock.py")]
    bad = ("mrm.plant", "mrm.sim", "mrm.params.realize", "mrm.validation")
    for f in files:
        tree = ast.parse(f.read_text())
        for node in ast.walk(tree):
            mods = []
            if isinstance(node, ast.Import):
                mods = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module:
                mods = [node.module]
            for m in mods:
                assert not any(m == b or m.startswith(b + ".") for b in bad), (f.name, m)


# ----------------------------------------------------------- per-world state, reset, lock verification, target headroom

def _cyclic_spec(batch):
    cfg = load_lightmatter_2026(overrides=["controller_interface.bind.tx.assignment=controller"], knowledge=KNOW)
    return make_spec(cfg, batch)


def _set_pattern_maps(c, b, fsr_hz, rng, n_events=11):
    """World b: ring n meets its lines in the predicted order of a heater-up sweep from line n + 3, at
    w = 0.06 + 0.55 v (v in FSR units) plus 1 mdrive noise."""
    from mrm.control.calibration import physics_predicted_crossing_pattern
    grid = np.array(c.spec.line_grid_hz)
    want = []
    for n in range(c.N):
        v, lines, _ = physics_predicted_crossing_pattern(grid, fsr_hz, (n + 3) % c.L, n_events)
        c.events[b][n] = 0.06 + 0.55 * v + rng.normal(0.0, 0.001, v.size)
        c.ev_floor_w[b][n] = c.events[b][n] - 0.02
        c.ev_height[b][n] = np.full(v.size, 30000.0)
        want.append(lines)
    return want


def test_state_is_per_world_and_reset_clears_it():
    """B = 2 with different FSRs (window B 1.8 THz, window A 1.47 THz): each world's fresh-map labels use its OWN
    bank fit (the bank fit was one attribute shared by all worlds, so world 0 was labelled with world 1's FSR);
    the up-sweep step is per world; reset clears the first-step sync and the bank fits."""
    spec = _cyclic_spec(2)
    c = WdmSupervisor(policy="cyclic")
    c.reset(spec)
    rng = np.random.default_rng(4)
    want0 = _set_pattern_maps(c, 0, 1.8e12, rng)
    want1 = _set_pattern_maps(c, 1, 1.47e12, rng)
    c._helper_label_bank(0)
    c._helper_label_bank(1)
    assert c.fits[0][0]["fsr_hz"] == pytest.approx(1.8e12, rel=0.02)
    assert c.fits[1][0]["fsr_hz"] == pytest.approx(1.47e12, rel=0.02)
    for n in (0, 3):
        c._helper_label_fresh_map(0, n)
        np.testing.assert_array_equal(c.labels[0][n], want0[n])
        c._helper_label_fresh_map(1, n)
        np.testing.assert_array_equal(c.labels[1][n], want1[n])
    c.fsm.helper_up_sweep_step[0] = 0.01
    assert np.all(c.fsm.helper_up_sweep_step[1] == c.fsm.dw_up0)
    c._synced = True
    c.reset(spec)
    assert c._synced is False and c.fits == [None, None] and c.t0 is None


def test_verify_lock_flags_a_displaced_comb():
    """Telemetry rule: a lock is vouched for only if the found resonance and the last resonance the up-search passed
    sit where the map put them (common drift within 0.3 of the local spacing). A comb shifted by half a spacing (the
    ring warmer than during its map) is flagged; a 6 mdrive drift (one map step, typical) is not."""
    spec = _cyclic_spec(1)
    c = WdmSupervisor(policy="fixed")
    c.reset(spec)
    rng = np.random.default_rng(2)
    _set_pattern_maps(c, 0, 1.8e12, rng)
    c.map_ok[0] = True
    f = c.fsm
    n, k = 2, 6
    c.target_ev[0, n] = k
    w = c.events[0][n]
    for shift, flagged in ((-0.006, False), (-0.5 * (w[k] - w[k - 1]), True)):
        f.sk_w[0, n, :k] = w[:k] + shift
        f.sk_n[0, n] = k
        f.w_event[0, n] = w[k] - 0.006               # the found resonance looks right in both cases
        c.drift_used[0, n] = 0.0
        c._validation_fresh_lock(0, n)
        assert bool(c.acq_uncertain[0, n]) == flagged, (shift, c.drift_meas[0, n])
    f.locked[0, n] = True
    assert c.telemetry()["line_confident"][0, n] == 0.0
    c.acq_uncertain[0, n] = False
    assert c.telemetry()["line_confident"][0, n] == 1.0


def test_planner_without_a_feasible_shift_takes_the_least_drive():
    """Cyclic policy, a supply so tight that no barrel shift fits: the planner takes the shift with the least total
    drive (the supply sequencing then flags what does not fit), not silently the declared map (the costliest one
    in these synthetic maps: line n is the last of ring n's lines)."""
    cfg = load_lightmatter_2026(overrides=["controller_interface.bind.tx.assignment=controller"], knowledge=KNOW)
    spec = make_spec(cfg, 1)
    c = _supervisor_with_maps(spec, "cyclic", supply_a=0.01)
    c._helper_plan_line_assignment(0)
    assert c.shift[0] == 3                          # every ring on its first resonance, line n + 3
    np.testing.assert_array_equal(c.target_line[0], (np.arange(8) + 3) % 8)


def test_track_rearms_assigned_rings_in_fail():
    """In TRACK a ring whose lock was lost and whose re-search FAILed (its line dark for a while) is re-armed after
    fail_rearm_s, in its own window; a ring that never got a line (assigned -1) stays parked. Before a fix a FAIL in
    TRACK was final."""
    from mrm.control.baselines.ramp_acquire import ST_FAIL, ST_UP
    spec = make_spec(load_lightmatter_2026(knowledge=KNOW), 1)
    c = WdmSupervisor(policy="fixed")
    c.reset(spec)
    f = c.fsm
    c.phase[0] = PH_TRACK
    f.state[0] = ST_LOCK
    mask = np.zeros((1, 8), bool)
    mask[0, [2, 5]] = True
    f.helper_start_search(mask, w_from=0.2, w_lo=0.25, w_hi=0.3)           # their last search: from 0.2 in [0.25, 0.3]
    f._helper_enter_fail(mask)
    f.w[0, [2, 5]] = 0.25
    c.assigned[0, 5] = -1
    f.fail_steps[0, [2, 5]] = f.rearm_steps - 1
    c._helper_track_step(0)
    assert f.state[0, 2] == ST_FAIL                           # not yet
    f.fail_steps[0, [2, 5]] = f.rearm_steps
    c._helper_track_step(0)
    assert f.state[0, 2] == ST_UP and f.w[0, 2] == pytest.approx(0.2) and f.w_lo[0, 2] == 0.25
    assert f.state[0, 5] == ST_FAIL


def test_warm_start_with_a_ring_without_table_entries():
    """A factory table in which ring 3 recorded no resonance (every drive NaN): the warm start leaves that ring
    without a target and plans the others as usual. Before the fix _ring_events raised IndexError: it set the floor
    drive of the first event even when there was none."""
    from mrm.control.calibration import FactoryCalTable
    spec = make_spec(load_lightmatter_2026(knowledge=KNOW), 1)
    N, L, E = spec.n_rings, spec.n_lines, 10            # E: event slots per ring
    w = np.full((1, N, E), np.nan)
    line = np.full((1, N, E), -1, np.int64)
    for n in range(N):
        if n != 3:
            w[0, n, :L] = 0.06 + 0.04 * np.arange(L)
            line[0, n, :L] = [(n + 3 + j) % L for j in range(L)]
    table = FactoryCalTable(code=np.full((1, N, E), -1), w=w, line=line, order=np.zeros((1, N, E), np.int64),
                            height=np.full((1, N, E), 30000.0), floor=np.full((1, N, E), 1000.0),
                            ok=np.ones((1, N), bool), fsr_hz=np.full((1, N), 1.8e12), scale=np.ones((1, N)),
                            t_cal_c=np.full(1, np.nan), q=2, code_max=65535, ambient_c=25.0)
    c = WdmSupervisor(policy="fixed", factory_table=table)
    c.reset(spec)
    assert all(a.size == 0 for a in c._helper_ring_events(0, 3))
    c._helper_plan_line_assignment(0)
    assert c.target_ev[0, 3] == -1
    others = np.arange(N) != 3
    assert np.all(c.target_ev[0, others] >= 0)


def test_any_policy_gives_no_target_to_a_ring_without_a_line():
    """Policy 'any' with more rings than lines (8 rings, 7 lines): the linear assignment leaves one ring without a
    line (target_line -1). That ring must get no target resonance either. Before the fix it got the resonance of
    line 0, which another ring holds, and a warm start would have acquired it there. The cold-start path asks
    _target_index for line -1 after the ring's fresh map, where -1 is also the label of a resonance whose line is
    unknown: it must find nothing."""
    from mrm.control.api import ControllerSpec
    spec = ControllerSpec.assembly_build(n_batch=1, n_rings=8, n_lines=7, tick_s=1e-6, update_rate_hz=1e5,
                                bind={"tx.assignment": "controller"})
    c = WdmSupervisor(policy="any")
    c.reset(spec)
    assert c.policy == "any"
    for n in range(8):                                  # ring n meets line (n + j) mod 7 at w = 0.06 + 0.04 j
        c.events[0][n] = 0.06 + 0.04 * np.arange(7)
        c.labels[0][n] = np.array([(n + j) % 7 for j in range(7)])
        c.ev_floor_w[0][n] = c.events[0][n] - 0.02
        c.ev_height[0][n] = np.full(7, 30000.0)
    c._helper_plan_line_assignment(0)
    lines = c.target_line[0]
    free = np.flatnonzero(lines < 0)
    assert free.size == 1 and sorted(lines[lines >= 0].tolist()) == list(range(7))
    assert c.target_ev[0, free[0]] == -1
    c.labels[0][free[0]] = np.full(7, -1)               # a map whose labels are all unknown
    assert c._helper_target_index(0, int(free[0]), -1) == -1
