"""Checks mrm.control.calibration: the knowledge gate, the nominal heater model, line labels and the factory sweep.

Read this first
---------------
- The knowledge gate: a nominal design value reaches a controller only when its knowledge token is granted.
- The nominal heater model of the controller against the plant's heater driver.
- The line labels read from a sweep pattern (cold start, scenario B5): which laser line each resonance crossing is.
- The simulated factory calibration on a test station (the reference bench of test_ctrl_b_plant.py).
- The priors cover the uncertainty set: the FSR hypotheses and the heater drive-law hypothesis.
"""
from __future__ import annotations


import numpy as np
import pytest

from mrm.control import calibration
from mrm.control.calibration import (FactoryProcedure, helper_code_from_drive, assembly_factory_cal_table, physics_heater_current_a, physics_heater_power_w,
                                     solver_label_bank_by_pattern, solver_label_lines_by_pattern, assembly_nominal_design,
                                     physics_predicted_crossing_pattern, helper_drive_from_code)
from mrm.plant import electrical

from test_ctrl_b_plant import RefBenchFactory, load_lightmatter_2026, make_spec, realize

ALL_KNOWLEDGE = ["line_grid", "ring_to_line", "heater_nominal", "optics_nominal", "dlambda_dt_nominal",
                 "monitor_nominal"]


def test_knowledge_gate():
    """Nominal values reach a controller only with their token. lightmatter_2026_eight_ring_transmitter's own knowledge (line_grid, ring_to_line)
    releases none of the device numbers."""
    spec = make_spec(load_lightmatter_2026(), 1)
    d = assembly_nominal_design(spec)
    assert d.heater_law is None and d.q_loaded is None and d.s0_m_per_k is None and d.physics_fwhm_w is None
    assert d.lambda0_m is not None                     # the line grid is known
    spec = make_spec(load_lightmatter_2026(knowledge=["heater_r_nominal"]), 1)   # releases the heater resistance only
    d = assembly_nominal_design(spec)
    assert d.r_cold_ohm == pytest.approx(45.41) and d.heater_law is None and d.q_loaded is None
    # the group-A vocabulary (mrm.control.baselines.pi_lock.KNOWLEDGE_KEYS) releases the same fields
    spec = make_spec(load_lightmatter_2026(knowledge=["line_grid", "heater_law", "heater_efficiency", "linewidth"]), 1)
    d = assembly_nominal_design(spec)
    assert d.heater_law == "voltage" and d.p_fsr_w == pytest.approx(0.02545) and d.fsr_hz == pytest.approx(1.8e12)
    assert d.q_loaded == pytest.approx(3850.0) and d.offset_m is None and d.supply_current_max_a is None
    assert d.physics_fwhm_w is not None
    spec = make_spec(load_lightmatter_2026(knowledge=ALL_KNOWLEDGE), 1)
    d = assembly_nominal_design(spec)
    assert d.fsr_hz == pytest.approx(1.8e12) and d.q_loaded == pytest.approx(3850.0)
    assert d.physics_fwhm_m == pytest.approx(d.lambda0_m / 3850.0)
    assert d.supply_current_max_a == pytest.approx(0.15)
    # spec.nominal = None: nothing but the DAC facts
    from mrm.control.api import ControllerSpec
    bare = ControllerSpec.assembly_from_config(load_lightmatter_2026(knowledge=ALL_KNOWLEDGE), n_batch=1, nominal=None)
    assert assembly_nominal_design(bare).heater_law is None


def test_drive_coordinate_round_trip():
    for q in (1, 2):
        c = np.array([0, 1, 1000, 32768, 65535])
        np.testing.assert_array_equal(helper_code_from_drive(helper_drive_from_code(c, 65535, q), 65535, q), c)
    assert calibration.helper_drive_exponent("voltage") == 2 and calibration.helper_drive_exponent("power") == 1


def test_nominal_heater_model_against_the_plant_driver():
    """The controller's nominal heater law (heater_nominal knowledge) against the plant's driver law at the nominal
    world, with the heater-resistor temperature from the same droop model: within 3 % (TCR droop to first order)."""
    cfg = load_lightmatter_2026(knowledge=ALL_KNOWLEDGE)
    spec = make_spec(cfg, 1)
    d = assembly_nominal_design(spec)
    pp = realize(cfg, 1, nominal=True)
    hp = electrical.HeaterDriverParams.assembly_driver_from_plant(pp)
    codes = np.array([10000, 20000, 30000, 40000, 50000])
    p_ctrl = physics_heater_power_w(codes, d)
    i_ctrl = physics_heater_current_a(codes, d)
    # plant: V = V_fs code / code_max into R(T) = R0 (1 + TCR dT_h) with dT_h from the controller's own estimate
    v = hp.v_full_scale_v[0, 0] * codes / 65535.0
    r = hp.r_cold_ohm[0, 0] * (1.0 + d.y_per_w * p_ctrl)
    np.testing.assert_allclose(p_ctrl, v ** 2 / r, rtol=1e-9)
    np.testing.assert_allclose(i_ctrl, v / r, rtol=1e-9)
    # and the y used is the printed LIGHTMATTER_2025 droop fit (0.00904 /mW, CAL-4) within 15 %
    assert 0.85 * 9.04 < d.y_per_w < 1.15 * 9.04


def test_pattern_labels_lightmatter_2026_grid():
    """Synthetic sweeps: one FSR plus one crossing identifies every line (the empty gap between lines 4 and 3), for
    FSRs across window B, with a curved drive map and position noise; one crossing short of a full FSR is flagged
    as ambiguous rather than guessed."""
    f = 228.749e12 + (np.arange(8) - 3.5) * 400e9
    rng = np.random.default_rng(1)
    for fsr in (1.75e12, 1.8e12, 1.86e12):
        for first in (0, 3, 6):
            v, lines, _ = physics_predicted_crossing_pattern(f, fsr, first, 9)
            w_lin = 0.05 + 0.5 * v
            w = w_lin / (1.0 - 0.2 * w_lin) + rng.normal(0.0, 0.002, v.size)   # g_c inverse with c = 0.2
            out = solver_label_lines_by_pattern(w, f, fsr_range_hz=(1.53e12, 2.07e12))
            assert out["ok"], out
            np.testing.assert_array_equal(out["lines"], lines)
    v, lines, _ = physics_predicted_crossing_pattern(f, 1.8e12, 2, 7)
    short = solver_label_lines_by_pattern(0.05 + 0.5 * v, f)
    assert not short["ok"]


def test_pattern_labels_joint_bank():
    f = 228.749e12 + (np.arange(8) - 3.5) * 400e9
    rng = np.random.default_rng(2)
    evs, want = [], []
    for n in range(8):
        v, lines, _ = physics_predicted_crossing_pattern(f, 1.79e12, (n + 3) % 8, 9)
        evs.append(0.04 + 0.52 * v + rng.normal(0.0, 0.003, v.size))
        want.append(lines)
    fits = solver_label_bank_by_pattern(evs, f)
    for n in range(8):
        assert fits[n]["ok"], fits[n]
        np.testing.assert_array_equal(fits[n]["lines"], want[n])
    assert fits[0]["fsr_hz"] == pytest.approx(1.79e12, rel=0.01)


def test_factory_procedure_plan_and_scenario():
    cfg = load_lightmatter_2026(knowledge=ALL_KNOWLEDGE)
    spec = make_spec(cfg, 1)
    proc = FactoryProcedure()
    plan = proc.assembly_procedure_plan(spec)
    assert [len(g) for g in plan["groups"]] == [1] * 8                    # one ring at a time (default)
    assert [g[0] for g in plan["groups"]] == list(spec.bus_order)
    assert len(plan["sets"]) == 4 and plan["sets"][1].tolist() == [False, True] * 4
    # every all-lines sweep before any line-coding sweep
    assert [si for (_, _, _, si) in plan["schedule"][:8]] == [0] * 8
    # sized by the supply: 4 rings per group under the nominal 0.15 A at w_max = 0.85 (8 would break it)
    assert [len(g) for g in FactoryProcedure(group_size=None).assembly_procedure_plan(spec)["groups"]] == [4, 4]
    sc = proc.assembly_station_scenario(spec)
    arr = sc.assembly_scenario_arrays(dt_s=spec.tick_s, n_rings=8, n_lines=8, batch=1, aggressor_sites=())
    cache = arr.cache_draw_history()
    per = plan["period_ticks"]
    for (a, b, gi, si) in plan["schedule"][:4]:
        mid = (a + b) // 2 * per
        np.testing.assert_allclose(arr.assembly_signals_at_tick(mid, cache)["laser.line_enable"][0], plan["sets"][si].astype(float))
    assert arr.assembly_signals_at_tick(0, cache)["thermal.t_base_k"][0, 0] == pytest.approx(298.15)
    # without the supply knowledge one ring at a time
    assert all(len(g) == 1 for g in FactoryProcedure(group_size=None).assembly_procedure_plan(make_spec(load_lightmatter_2026(), 1))["groups"])


@pytest.mark.slow
def test_factory_cal_on_the_reference_bench():
    """The full simulated factory sweep on the reference plant (nominal lightmatter_2026_eight_ring_transmitter): every ring's resonances labelled, and
    the labels agree with Truth (the line each resonance's drive puts the ring on, checked by a static run)."""
    cfg = load_lightmatter_2026(knowledge=ALL_KNOWLEDGE)
    pp = realize(cfg, 1, nominal=True)
    spec = make_spec(cfg, 1)
    tab = assembly_factory_cal_table(RefBenchFactory(pp, cfg, spec), FactoryProcedure())
    assert np.all(tab.ok[0]), (tab.ok, tab.notes)
    assert 24.0 < tab.t_cal_c[0] < 40.0                 # the die sensor during the sweeps (station at 25 degC)
    # the expected lightmatter_2026_eight_ring_transmitter nominal pattern: ring n meets line n + 3 first (or the next order), then the cyclic order
    # L0, L4, (empty gap), L3, L7, L2, L6, L1, L5
    cyc = [0, 4, 3, 7, 2, 6, 1, 5]
    for n in range(8):
        w, ln = tab.helper_sorted_ring_events(0, n)
        assert w.size >= 9
        k = cyc.index(int(ln[0]))
        np.testing.assert_array_equal(ln[:8], [cyc[(k + j) % 8] for j in range(8)])
    print("\nfactory table (nominal): " + "; ".join(f"ring {n}: {tab.helper_sorted_ring_events(0, n)[1][:9].tolist()}"
                                                    for n in range(8)))


# --------------------------------- priors that cover the uncertainty set, the drive-law hypothesis, plain-mapping units

LIGHTMATTER_2026_GRID = 228.749e12 + (np.arange(8) - 3.5) * 400e9


def test_fsr_prior_covers_every_fsr_hypothesis():
    """The FSR is a hypothesis of the uncertainty set (window B 1.8 THz default, window A 1.47 THz, stress 1.53 /
    1.60 / 1.72 / 1.88 THz). The pattern fit's window must contain all of them. An earlier nominal +- 15 %
    (1.53-2.07 THz) excluded window A, and a window-A world was then labelled wrongly AND confidently (closed loop,
    sampled lightmatter_2026_eight_ring_transmitter world)."""
    d = assembly_nominal_design(make_spec(load_lightmatter_2026(knowledge=ALL_KNOWLEDGE), 1))
    assert d.fsr_range_hz == pytest.approx((1.4e12, 1.9e12))
    lo, hi = calibration.helper_fsr_prior_hz(d)
    for fsr in (1.47e12, 1.53e12, 1.60e12, 1.72e12, 1.8e12, 1.88e12):
        assert lo < fsr < hi
    no_optics = assembly_nominal_design(make_spec(load_lightmatter_2026(), 1))                  # no optics knowledge: the wide prior
    assert calibration.helper_fsr_prior_hz(no_optics) == (1.3e12, 2.1e12)


def test_pattern_labels_window_a():
    """A window-A map (FSR 1.47 THz) is labelled right inside the knowledge-gated prior and never confidently wrong.
    The former prior (nominal +- 15 %, 1.53-2.07 THz) cannot hold the true FSR, and the curvature then aliases a
    window-A pattern onto a window-B one: wrong labels reported as confident (the defect this test pins)."""
    d = assembly_nominal_design(make_spec(load_lightmatter_2026(knowledge=ALL_KNOWLEDGE), 1))
    rng = np.random.default_rng(5)
    n_ok = old_wrong = 0
    for first in range(8):
        v, lines, _ = physics_predicted_crossing_pattern(LIGHTMATTER_2026_GRID, 1.47e12, first, 10)
        w = 0.05 + 0.55 * v + rng.normal(0.0, 0.002, v.size)
        out = solver_label_lines_by_pattern(w, LIGHTMATTER_2026_GRID, fsr_range_hz=calibration.helper_fsr_prior_hz(d))
        assert not out["ok"] or np.array_equal(out["lines"], lines), (first, out)
        n_ok += bool(out["ok"])
        old = solver_label_lines_by_pattern(w, LIGHTMATTER_2026_GRID, fsr_range_hz=(1.53e12, 2.07e12), amb_min=1.5,
                                     require_interior=False)          # the former prior and acceptance rule
        old_wrong += bool(old["ok"] and not np.array_equal(old["lines"], lines))
    assert n_ok >= 6, n_ok
    assert old_wrong >= 1                     # the former prior's failure mode, for the record


def test_pattern_labels_drive_law_mismatch():
    """The heater drive law is a hypothesis. A power-linear driver (power) read in the q = 2 coordinate
    gives P ~ w^(1/2), which the one-parameter curvature cannot represent; with law_exponents the fit labels such
    maps right, and never confidently wrong over the FSR hypotheses (synthetic maps, 2 mdrive noise)."""
    d = assembly_nominal_design(make_spec(load_lightmatter_2026(knowledge=ALL_KNOWLEDGE), 1))
    prior = calibration.helper_fsr_prior_hz(d)
    ex = calibration.helper_law_exponents(d, 2)
    assert ex == (1.0, 0.5) and calibration.helper_law_exponents(d, 1) == (1.0, 2.0)
    rng = np.random.default_rng(1)
    right = wrong = 0
    for fsr in (1.47e12, 1.72e12, 1.8e12, 1.88e12):
        for first in range(0, 8, 2):
            v, lines, _ = physics_predicted_crossing_pattern(LIGHTMATTER_2026_GRID, fsr, first, 10)
            p = 0.05 + 0.5 * v                                    # heater power in units of the full scale
            w = p ** 2 / 0.6 + rng.normal(0.0, 0.002, v.size)     # the q = 2 coordinate of a power-linear driver
            out = solver_label_lines_by_pattern(w, LIGHTMATTER_2026_GRID, fsr_range_hz=prior, exponents=ex)
            right += bool(out["ok"] and np.array_equal(out["lines"], lines))
            wrong += bool(out["ok"] and not np.array_equal(out["lines"], lines))
            assert out["exponent"] in ex
    assert wrong == 0 and right >= 12, (right, wrong)


def test_nominal_design_from_a_plain_mapping_is_si():
    """spec.nominal may be a plain mapping in config units (mrm.control.api.nominal_line_grid_hz accepts one): the
    nominal design must still be SI (the unit suffix converts; docs/reference/ARCHITECTURE.md, "Units, naming, provenance")."""
    import dataclasses
    spec = make_spec(load_lightmatter_2026(knowledge=ALL_KNOWLEDGE), 1)
    ref = assembly_nominal_design(spec)
    plain = {"ring.heater.driver_mode": "voltage", "ring.heater.full_scale_v": {"value": 2.5},
             "ring.heater.r_cold_ohm": 45.41, "ring.heater.p_fsr_mw": 25.45, "ring.optics.fsr_thz": {"value": 1.8,
             "range": [1.4, 1.9]}, "ring.optics.q_loaded": 3850, "ring.optics.resonance_offset_nm": 7.6,
             "ring.optics.resonance_offset_ref_temp_c": 25.0}
    d = assembly_nominal_design(dataclasses.replace(spec, nominal=plain))
    assert d.p_fsr_w == pytest.approx(0.02545) and d.fsr_hz == pytest.approx(1.8e12)
    assert d.offset_m == pytest.approx(7.6e-9) and d.offset_ref_temp_k == pytest.approx(298.15)
    assert d.fsr_range_hz == pytest.approx((1.4e12, 1.9e12)) and d.physics_fwhm_m == pytest.approx(ref.physics_fwhm_m)


def test_public_names_resolve():
    for name in calibration.__all__:
        assert hasattr(calibration, name), name
