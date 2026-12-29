"""Checks mrm.params.realize: worlds against devices, counter-RNG keying, geometry Jacobians, shapes, and the timing
and lag rules.

Read this first
---------------
assembly_device_worlds(cfg, B, seeds) draws B worlds and returns a PlantParams of read-only (B, ...) arrays. Two kinds of draw stay
apart: an uncertainty world (one draw per world, shared by every ring: a hypothesis or an interval of the uncertainty
set) and a device (per-ring variation, with its own seed stream). Every value is derived after sampling, so the
relations hold in every world. Element b of a batch equals a B = 1 run with seed base + b. A geometry error moves the
resonance and the couplers through the Jacobians of the mode and coupling artefacts. Further rules: latencies are
whole ticks, the lagged cross-ring self-heating gain per substep stays below SELFHEAT_LAG_GAIN_MAX, and nothing under
mrm/plant imports the config loader.

"The design review" below means docs/research/07_DESIGN_CRITIQUE.md.
"""
import copy
import os
import subprocess
import sys
from dataclasses import fields
from pathlib import Path

import numpy as np
import pytest

from mrm.params.realize import SELFHEAT_LAG_GAIN_MAX
from mrm.params.config import ConfigError, io_load_device, io_read_yaml
from mrm.params.realize import PlantParams, RealizeError, assembly_device_worlds

MINI = Path(__file__).resolve().parents[1] / "data" / "mini.yaml"   # the small 4-ring test config
ROOT = Path(__file__).resolve().parents[2]                           # repository root


def _mini_dict():
    """A fresh copy of tests/data/mini.yaml as a dict (safe to modify)."""
    return copy.deepcopy(io_read_yaml(MINI.read_text()))


@pytest.fixture(scope="module")
def cfg():
    return io_load_device(MINI)


def _arrays(p: PlantParams):
    """Every batched numeric array of a PlantParams, by name."""
    out = {}
    for f in fields(p):
        group = getattr(p, f.name)
        if f.name == "layout" or not hasattr(group, "__dataclass_fields__"):
            continue
        for gf in fields(group):
            v = getattr(group, gf.name)
            if isinstance(v, np.ndarray) and v.ndim >= 2 and v.shape[0] == p.batch:
                out[f"{f.name}.{gf.name}"] = v
    return out


def test_shapes_and_readonly(cfg):
    B, N, L = 5, cfg.helper_ring_count, cfg.helper_line_count
    p = assembly_device_worlds(cfg, B, 0, thermal_hook=None)
    opt = p.optics
    assert opt.q_loaded.shape == (B, N) and opt.t_ref_k.shape == (B, 1) and p.laser.power_w.shape == (B, L)
    assert opt.order.dtype == np.int64 and p.timing.monitor_latency_ticks.dtype == np.int64
    assert p.heater.driver_mode.shape == (B, 1) and p.heater.dac_bit_err_z.shape == (B, N, 16)
    assert p.temp_sensors.offset_k.shape == (B, 1)
    for name, a in _arrays(p).items():
        assert a.dtype in (np.float64, np.int64, np.complex128), name
        assert not a.flags.writeable, name
        assert a.shape[1] in (1, N, L, len(p.temp_sensors.names)), name
    assert p.flags.packing_flag_codes().dtype == np.int32
    assert p.layout.ring_xy_m.shape == (N, 2)


def test_relations_close_after_realize(cfg):
    for mode in ("nominal", "sample", "lhs"):
        p = assembly_device_worlds(cfg, 32, 3, uncertainty=mode, thermal_hook=None)
        assert all(v <= 1e-12 for v in p.diagnostics["relation_residuals"].values()), mode


def test_element_b_equals_single_run(cfg):
    big = assembly_device_worlds(cfg, 12, 100, thermal_hook=None)
    for b in (0, 5, 11):
        one = assembly_device_worlds(cfg, 1, 100 + b, thermal_hook=None)
        sel = big.helper_select_world(b)
        a1, a2 = _arrays(sel), _arrays(one)
        assert a1.keys() == a2.keys()
        for k in a1:
            np.testing.assert_array_equal(a1[k], a2[k], err_msg=k)
        for k in big.world:
            np.testing.assert_array_equal(big.world[k][b:b + 1], one.world[k], err_msg=k)


@pytest.mark.parametrize("variation", ["off", "sample"])
def test_evidence_for_a_different_world_cannot_change_the_ring_radius(variation):
    """A measured free spectral range determines radius. An assumed spacing is instead inferred from radius.
    Changing batch size must preserve each world's physical inputs, equations and evidence decision."""
    device = _mini_dict()
    device["ring"]["geometry"]["radius_um"] = dict(value=6.65, provenance="literature", source="R06", generation="none")
    device["ring"]["optics"]["fsr_thz"]["alternatives"]["window_a"].update(value=1.78, provenance="assumed")
    device["relations"] = {"R3_geometry": {"tolerance_rel": 0.1}}
    cfg = io_load_device(device)
    options = dict(uncertainty="sample", variation=variation, thermal_hook=None)
    batch = assembly_device_worlds(cfg, 4, 10, **options)
    assert set(batch.world["fsr"]) == {0, 1}
    for world in range(4):
        single = assembly_device_worlds(cfg, 1, 10 + world, **options)
        selected = batch.helper_select_world(world)
        np.testing.assert_array_equal(selected.optics.radius_m, single.optics.radius_m)
        np.testing.assert_array_equal(selected.optics.fsr_hz, single.optics.fsr_hz)
        assert selected.derivations == single.derivations
        assert selected.diagnostics["relation_notes"] == single.diagnostics["relation_notes"]
        if variation == "off":
            # c / (2 pi n_g FSR) fixes the radius for the measured 1.8 THz spacing.
            expected = 299792458 / (2 * np.pi * 4.0 * 1.8e12) if single.world["fsr"][0] == 0 else 6.65e-6
            np.testing.assert_allclose(selected.optics.radius_m, expected, rtol=1e-14, atol=0)


def test_worlds_and_devices_use_separate_streams(cfg):
    a = assembly_device_worlds(cfg, 8, {"device": 1, "uncertainty": 7}, thermal_hook=None)
    b = assembly_device_worlds(cfg, 8, {"device": 2, "uncertainty": 7}, thermal_hook=None)
    c = assembly_device_worlds(cfg, 8, {"device": 1, "uncertainty": 8}, thermal_hook=None)
    for k in a.world:
        np.testing.assert_array_equal(a.world[k], b.world[k])          # same worlds, other devices
    assert not np.array_equal(a.heater.r_cold_ohm, b.heater.r_cold_ohm)
    np.testing.assert_array_equal(a.heater.r_cold_ohm, c.heater.r_cold_ohm)   # same devices, other worlds
    assert not np.array_equal(a.world["q_loaded"], c.world["q_loaded"])


def test_uncertainty_is_per_world_variation_per_ring(cfg):
    p = assembly_device_worlds(cfg, 16, 0, thermal_hook=None)
    r = p.heater.r_cold_ohm                       # per-device variation: differs ring to ring
    assert np.all(np.std(r, axis=1) > 0)
    # the Q_L anchor is a die-level epistemic draw: it is the Q_L of the nominal-geometry device of each world, equal
    # across rings; a device of a sampled geometry has its own couplers, so its Q_L follows them
    n = assembly_device_worlds(cfg, 16, 0, variation="off", thermal_hook=None)
    q = n.optics.q_loaded
    assert np.all(q == q[:, :1]) and np.unique(q[:, 0]).size == 16
    np.testing.assert_allclose(p.world["q_loaded"], q[:, 0])
    np.testing.assert_array_equal(p.world["q_loaded"], n.world["q_loaded"])
    assert 3500 <= q.min() and q.max() <= 4200
    assert np.all(np.std(p.optics.q_loaded, axis=1) > 0)
    np.testing.assert_allclose(p.optics.q_loaded.mean(axis=1), q[:, 0], rtol=0.05)


def test_nominal_mode_and_variation_off(cfg):
    p = assembly_device_worlds(cfg, 3, 9, uncertainty="nominal", variation="off", thermal_hook=None)
    assert np.all(p.optics.q_loaded == 3800)
    assert np.all(p.heater.r_cold_ohm == 45.4)
    assert np.all(p.world["thermo_optic"] == 0)
    np.testing.assert_allclose(p.thermal.dlambda_dt_s0_m_per_k, 67.5e-12, rtol=1e-15)
    assert np.all(p.timing.latency_scale == 1.0)


def test_hypothesis_frequencies_follow_weights(cfg):
    p = assembly_device_worlds(cfg, 4000, 0, variation="off", thermal_hook=None)
    idx = p.world["thermo_optic"]
    frac = np.bincount(idx, minlength=3) / idx.size
    np.testing.assert_allclose(frac, [0.5, 0.25, 0.25], atol=0.03)
    s0 = np.round(p.thermal.dlambda_dt_s0_m_per_k[:, 0] * 1e12, 9)
    beta = p.thermal.dlambda_dt_beta_per_k[:, 0]
    assert np.all(s0[idx == 1] == 86.0) and np.all(beta[idx == 1] == 0.0)     # H86 sets both leaves
    assert np.all(s0[idx == 2] == 62.5) and np.all(beta[idx == 2] == 1.4e-3)
    drv = p.heater.driver_mode[:, 0]
    assert set(np.unique(drv)) == {0, 1}


def test_pinned_and_lhs(cfg):
    pinned = io_load_device(MINI, alts={"uncertainty.thermo_optic": "H86", "uncertainty.q_loaded": "low_q"})
    p = assembly_device_worlds(pinned, 50, 0, variation="off", thermal_hook=None)     # the anchor (nominal-geometry device)
    np.testing.assert_allclose(p.thermal.dlambda_dt_s0_m_per_k, 86e-12, rtol=1e-15)
    assert np.all(p.optics.q_loaded == 2600)
    lhs = assembly_device_worlds(cfg, 40, 0, uncertainty="lhs", variation="off", thermal_hook=None)
    u = (lhs.world["q_loaded"] - 3500) / 700
    assert np.array_equal(np.sort(np.floor(u * 40)), np.arange(40))     # one point per stratum


def test_grid(cfg):
    p = assembly_device_worlds(cfg, 3, 0, grid={"ring.optics.q_loaded": [3600, 3800, 4000]}, variation="off", thermal_hook=None)
    np.testing.assert_array_equal(p.optics.q_loaded[:, 0], [3600, 3800, 4000])
    with pytest.raises(RealizeError, match="3 values"):
        assembly_device_worlds(cfg, 3, 0, grid={"ring.optics.q_loaded": [1, 2]}, thermal_hook=None)


def test_latency_scale_quantized(cfg):
    p = assembly_device_worlds(cfg, 64, 0, variation="off", thermal_hook=None)
    s = p.timing.latency_scale[:, 0]
    np.testing.assert_array_equal(p.timing.monitor_latency_ticks[:, 0], np.rint(2 * s).astype(np.int64))
    np.testing.assert_array_equal(p.temp_sensors.latency_ticks[:, 0], np.rint(1000 * s).astype(np.int64))
    assert p.timing.adc_period_ticks == 4 and p.timing.integration_window_ticks == 2
    assert p.timing.controller_period_ticks == 10


def test_variation_truncated_to_range():
    d = _mini_dict()
    d["ring"]["monitor"]["responsivity_a_per_w"]["range"] = [0.94, 0.96]
    d["variation"]["ring.monitor.responsivity_a_per_w"] = {"level": "ring", "ring_sigma": 0.05,
                                                            "provenance": "assumed", "generation": "none",
                                                            "source": "TEST"}
    p = assembly_device_worlds(io_load_device(d), 200, 0, thermal_hook=None)
    r = p.monitor.responsivity_a_per_w
    assert r.min() >= 0.94 and r.max() <= 0.96 and r.std() > 0.004


def test_correlated_uniform_ring_errors_keep_their_bounds_and_distance_law():
    """Uniform responsivity errors must stay within their specified support even on neighboring rings."""
    d = _mini_dict()
    path = "ring.monitor.responsivity_a_per_w"
    sigma, decay_um = 0.02, 50.0
    d["variation"] = {path: {"level": "ring", "dist": "uniform", "ring_sigma": sigma,
                             "corr_length_um": decay_um, "truncate": False,
                             "provenance": "assumed", "generation": "none", "source": "TEST"}}
    cfg = io_load_device(d)
    p = assembly_device_worlds(cfg, 4000, 7, uncertainty="nominal", thermal_hook=None)
    z = (p.monitor.responsivity_a_per_w - cfg.helper_device_value(path)) / sigma
    # A centered uniform with standard deviation one lies between -sqrt(3) and sqrt(3).
    assert np.abs(z).max() <= np.sqrt(3) + 1e-12
    np.testing.assert_allclose(np.mean(z ** 4, axis=0), 9 / 5, atol=0.13)
    expected_corr = np.exp(-p.layout.ring_distance_m * 1e6 / decay_um)
    np.testing.assert_allclose(np.corrcoef(z, rowvar=False), expected_corr, atol=0.05)
    single = assembly_device_worlds(cfg, 1, 40, uncertainty="nominal", thermal_hook=None)
    np.testing.assert_array_equal(single.monitor.responsivity_a_per_w[0], p.monitor.responsivity_a_per_w[33])


@pytest.mark.parametrize(("settings", "message"), [
    ({"level": "die", "die_sigma": 0.01, "corr_length_um": 50}, "spatial correlation needs level ring"),
    ({"level": "ring", "rel_sigma": 0.01, "ring_sigma": 0.02}, "choose rel_sigma"),
    ({"level": "ring", "rel_sigma": 0.01, "dist": "lognormal"}, "lognormal local spread uses"),
])
def test_undefined_fabrication_spread_is_explained_before_running(settings, message):
    """A device description must use each requested tolerance and an implemented distribution."""
    d = _mini_dict()
    d["variation"]["ring.monitor.responsivity_a_per_w"] = dict(
        settings, provenance="assumed", generation="none", source="TEST")
    with pytest.raises(ConfigError, match=message):
        io_load_device(d)


@pytest.mark.parametrize("seeds", [[1.5], [True], np.array([2**63], dtype=np.uint64)])
def test_explicit_world_seeds_do_not_silently_change_identity(cfg, seeds):
    with pytest.raises(RealizeError, match="seeds"):
        assembly_device_worlds(cfg, 1, seeds, thermal_hook=None)


def test_truncated_tail_reaches_the_device_world():
    """The monitor current must fall inside the specified range even ten standard deviations from its mean."""
    d = _mini_dict()
    d["uncertainty"]["dark"] = {"kind": "dist", "target": "ring.monitor.dark_i0_na", "dist": "normal",
                                "mean": 1.0, "sigma": 0.1, "truncate": [2.0, 2.1], "provenance": "assumed",
                                "generation": "none", "source": "TEST"}
    p = assembly_device_worlds(io_load_device(d), 50, 0, variation="off", thermal_hook=None)
    assert np.all((p.world["dark"] >= 2.0) & (p.world["dark"] <= 2.1))
    assert np.unique(p.world["dark"]).size == 50


def test_width_and_gap_with_canceling_linear_loss_slopes_use_the_solver_log_slopes():
    """A wider guide closes its gap. Equal linear sensitivities can conceal unequal log sensitivities."""
    d = _mini_dict()
    d["variation"] = {"geometry": {"width": {"ring_sigma_nm": 0.1}, "width_closes_gaps": True,
                                   "provenance": "assumed", "generation": "none", "source": "TEST"}}
    # Both tables have a linear secant of 1 dB/cm/nm across ±1 nm, but different log ratios.
    d["ring"]["geometry"]["jacobian"]["value"] = {
        "d": ["width_nm", "gap_drop_nm"], "of": {"alpha_rad_db_per_cm_per_nm": [1, 1]},
        "evaluations": {
            "width_nm": {"step_nm": 1, "plus": {"alpha_rad": 4}, "minus": {"alpha_rad": 2}},
            "gap_drop_nm": {"step_nm": 1, "plus": {"alpha_rad": 3}, "minus": {"alpha_rad": 1}},
        },
    }
    cfg = io_load_device(d)
    path = "ring.optics.loss_budget.alpha_bend_radiation_db_per_cm"
    p = assembly_device_worlds(cfg, 10, 2, uncertainty="nominal", thermal_hook=None)
    width_nm = p.diagnostics["geometry_draws_nm"]["width"]
    # The miniature device has one Jacobian and no drop-dispersion input.
    assert p.derivations["derived.geometry.dln_kappa2_drop"].inputs == ("ring.geometry.jacobian",)
    # At fixed center spacing the edge gap moves by minus the sampled width.
    expected = cfg.helper_value_in_si(path) * np.exp(0.5 * (np.log(2) - np.log(3)) * width_nm)
    np.testing.assert_allclose(p.values[path], expected, rtol=2e-14)


def test_geometry_jacobian_correlation():
    """The sampled correlation of (resonance offset, K_d^2) matches the prediction from the geometry Jacobian."""
    d = _mini_dict()
    d["variation"] = {"geometry": {"width": {"die_sigma_nm": 2.0, "ring_sigma_nm": 1.0},
                                   "gap_drop": {"ring_sigma_nm": 3.0},
                                   "jacobians": ["ring.geometry.jacobian"],
                                   "provenance": "assumed", "generation": "none", "source": "TEST"}}
    j1, j2, j3 = 1.5, 0.01, -0.02          # d lambda_res/dw (nm/nm), d ln K_d^2/dw, d ln K_d^2/d gap (per nm)
    d["ring"]["geometry"]["jacobian"]["value"] = {
        "d": ["width_nm", "gap_drop_nm"],
        "of": {"lambda_res_nm_per_nm": [j1, 0.0], "ln_kappa2_drop_per_nm": [j2, j3]}}
    cfg = io_load_device(d)
    p = assembly_device_worlds(cfg, 3000, 0, uncertainty="nominal", thermal_hook=None)
    off = p.optics.resonance_offset_m.ravel() * 1e9
    # K_d^2 of each device is the nominal device's times exp(J dg) (mini has no drop dispersion); ln Q_d = ln(omega
    # T_rt) - ln(-ln(1 - K^2)) also moves with the device's resonance, so the Jacobian statement is about K^2
    ln_kd = np.log(p.optics.kappa2_drop.ravel())
    var_w = 2.0 ** 2 + 1.0 ** 2
    pred = -(j1 * j2 * var_w) / np.sqrt(j1 ** 2 * var_w * (j2 ** 2 * var_w + j3 ** 2 * 3.0 ** 2))
    got = np.corrcoef(off, ln_kd)[0, 1]
    assert got == pytest.approx(pred, abs=0.03)
    # offset moves by -j1 per nm of width (offset = line - resonance) and its spread is j1*sqrt(var_w)
    assert np.std(off) == pytest.approx(j1 * np.sqrt(var_w), rel=0.05)
    assert np.mean(off) == pytest.approx(7.6, abs=0.1)
    g = p.diagnostics["geometry_draws_nm"]["width"]
    np.testing.assert_allclose(off.reshape(3000, -1), 7.6 - j1 * g, rtol=0, atol=1e-9)


def test_geometry_jacobian_cannot_move_a_free_member():
    """A leaf output (n_g, s0, ...) needs a given leaf; a coupler output moves the per-pass coupling whichever R4
    member is free (test_params_review.py::test_mini_coupling_jacobian_moves_a_free_coupler)."""
    d = _mini_dict()
    d["ring"]["geometry"]["radius_um"] = {"value": 6.6, "provenance": "assumed", "generation": "none", "source": "TEST"}
    d["ring"]["optics"]["n_g"] = {"value": None, "provenance": "derived"}
    d["ring"]["geometry"]["jacobian"]["value"]["of"]["n_g_per_nm"] = [0.001, 0.0]
    with pytest.raises(RealizeError, match="n_g"):
        assembly_device_worlds(io_load_device(d), 4, 0, thermal_hook=None)


def test_timing_rules():
    d = _mini_dict()
    d["ring"]["monitor"]["integration_window_s"]["value"] = 5e-6       # longer than the 4 us ADC period
    with pytest.raises(RealizeError, match="integration_window"):
        assembly_device_worlds(io_load_device(d), 1, 0, thermal_hook=None)


def test_selfheat_lag_bound():
    d = _mini_dict()
    ring_thermal = d["ring"]["thermal"]
    ring_thermal["xt_tau_min_s"]["value"] = 2e-6
    ring_thermal["xt_tau_ref_s"]["value"] = 2e-6
    ring_thermal["xt_nearest_frac"]["value"] = 0.1
    ring_thermal["xt_tau_far_s"]["value"] = 2e-6
    with pytest.raises(RealizeError, match="per-substep gain"):
        assembly_device_worlds(io_load_device(d), 1, 0, uncertainty="nominal", variation="off", thermal_hook=None)


def test_thermal_inputs_without_hook(cfg):
    p = assembly_device_worlds(cfg, 4, 0, thermal_hook=None)
    tin = p.thermal_inputs
    assert p.thermal.system is None and tin.model == "interim"
    assert tin.interim["tau_fast_s"].shape == (4, 1) and tin.interim["xt_dist_ref_m"][0, 0] == pytest.approx(60e-6)
    assert set(tin.scales) == {"time_scale_fast", "time_scale_slow"}
    assert tin.scaling_hypothesis == ("resistance",) * 4
    np.testing.assert_array_equal(tin.z_heater_ring_k_per_w, p.thermal.z_heater_ring_k_per_w)


def test_thermal_hook_auto(cfg):
    p = assembly_device_worlds(cfg, 4, 0)
    assert p.thermal.system is not None and p.diagnostics["thermal_hook"] == "mrm.plant.thermal"
    assert p.diagnostics["selfheat_lag_gain"] < SELFHEAT_LAG_GAIN_MAX


def test_numba_disabled_parity(cfg):
    code = ("import numpy as np; from mrm.params import io_load_device, assembly_device_worlds;"
            f"p = assembly_device_worlds(io_load_device(r'{MINI}'), 6, 4, thermal_hook=None);"
            "print(repr(np.concatenate([p.optics.q_loaded.ravel(), p.heater.r_cold_ohm.ravel(),"
            " p.optics.resonance_offset_m.ravel()]).tolist()))")
    env = dict(os.environ, NUMBA_DISABLE_JIT="1")
    out = subprocess.run([sys.executable, "-c", code], env=env, cwd=ROOT, capture_output=True, text=True, timeout=120)
    assert out.returncode == 0, out.stderr
    p = assembly_device_worlds(cfg, 6, 4, thermal_hook=None)
    ref = np.concatenate([p.optics.q_loaded.ravel(), p.heater.r_cold_ohm.ravel(), p.optics.resonance_offset_m.ravel()])
    np.testing.assert_array_equal(np.array(eval(out.stdout.strip())), ref)


def test_plant_does_not_import_config():
    """Nothing under mrm/plant imports mrm.params.config (an AST scan): the plant sees only PlantParams."""
    import ast
    for path in (ROOT / "mrm" / "plant").rglob("*.py"):
        tree = ast.parse(path.read_text())
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module:
                assert not node.module.startswith("mrm.params.config"), path
                if node.module == "mrm.params":
                    assert "config" not in [a.name for a in node.names], path
            if isinstance(node, ast.Import):
                assert all(not a.name.startswith("mrm.params.config") for a in node.names), path


def test_alt_selection_survives_sampling():
    cfg = io_load_device(MINI, alts={"ring.optics.q_loaded": "talk"})
    p = assembly_device_worlds(cfg, 6, 0, variation="off", thermal_hook=None)    # the uncertainty draw does not redraw it
    assert np.all(p.optics.q_loaded == 3500)


def test_lightmatter_2026_device_splitting_is_independent_in_each_world():
    path = "ring.optics.backscatter_splitting_ghz"
    cfg = io_load_device("lightmatter_2026_eight_ring_transmitter")
    nominal = assembly_device_worlds(cfg, 1, 0, uncertainty="nominal", variation="off", thermal_hook=None)
    other_device = assembly_device_worlds(io_load_device("lightmatter_2026_eight_ring_transmitter", alts={path: "aim_ring"}), 1, 0, uncertainty="nominal",
                           variation="off", thermal_hook=None)
    batch = assembly_device_worlds(cfg, 2, 0, grid={path: [0, 7]}, variation="off", thermal_hook=None)
    assert batch.helper_select_world(0).flags.backscatter == 0
    assert batch.helper_select_world(1).flags.backscatter == 1
    assert np.all(nominal.optics.backscatter_splitting_hz == 0)
    assert np.all(other_device.optics.backscatter_splitting_hz == 7e9)
    assert np.all(batch.optics.backscatter_rb[0] == 0)
    assert np.all(np.abs(batch.optics.backscatter_rb[1]) > 0)


def test_backscatter_per_order():
    """Backscatter per longitudinal order: an independent complex beta per order with E|beta|^2 = (splitting/2)^2,
    and rb = 2 pi beta/FSR."""
    cfg = io_load_device(MINI, overrides={"ring.optics.backscatter_splitting_ghz": 4.0})
    p = assembly_device_worlds(cfg, 500, 0, thermal_hook=None)
    rb = p.optics.backscatter_rb
    assert rb.shape == (500, 4, 5) and rb.dtype == np.complex128
    beta = rb * p.optics.fsr_hz[:, :, None] / (2 * np.pi)
    assert np.mean(np.abs(beta) ** 2) == pytest.approx(4e18, rel=0.1)
    assert abs(np.mean(beta)) < 0.1 * 2e9
    off = assembly_device_worlds(io_load_device(MINI), 2, 0, thermal_hook=None)
    assert not np.any(off.optics.backscatter_rb)


# ----------------------------------------------------------------------------------------------------- review additions

def test_hypothesis_weights_with_numeric_choice_names():
    """Choices are strings internally; YAML weight keys written as numbers ({160: 0.7}) must still apply."""
    d = _mini_dict()
    d["ring"]["optics"]["q_loaded"]["alternatives"] = {"3500": {"value": 3500, "provenance": "printed"},
                                                       "4000": {"value": 4000, "provenance": "assumed"}}
    del d["uncertainty"]["q_loaded"]
    d["uncertainty"]["q_hyp"] = {"kind": "hypothesis", "target": "ring.optics.q_loaded",
                                 "choices": ["default", 3500, 4000], "nominal": "default",
                                 "weights": {"default": 0.0, 3500: 0.0, 4000: 1.0}, "provenance": "assumed",
                                 "generation": "none", "source": "TEST"}
    p = assembly_device_worlds(io_load_device(d), 100, 0, variation="off", thermal_hook=None)
    assert np.all(p.world["q_hyp"] == 2) and np.all(p.optics.q_loaded == 4000)


def test_pin_nominal_of_absolute_entry_keeps_the_leaf():
    """An absolute interval without a nominal, pinned to 'nominal', keeps the leaf value (it used to give nan)."""
    p = assembly_device_worlds(io_load_device(MINI, alts={"uncertainty.q_loaded": "nominal"}), 3, 0, variation="off", thermal_hook=None)
    assert np.all(p.optics.q_loaded == 3800)


def test_lognormal_dist_truncation_is_exact():
    d = _mini_dict()
    d["uncertainty"]["dark"] = {"kind": "dist", "target": "ring.monitor.dark_i0_na", "dist": "lognormal",
                                "mean": 5.0, "sigma": 0.8, "truncate": [1.0, 30.0], "provenance": "assumed",
                                "generation": "GF", "source": "R01"}
    x = assembly_device_worlds(io_load_device(d), 4000, 0, variation="off", thermal_hook=None).world["dark"]
    assert x.min() >= 1.0 and x.max() <= 30.0
    assert np.median(x) == pytest.approx(5.0, rel=0.05)          # mean is the median of the lognormal
    d["uncertainty"]["dark"].update(dist="normal", mean=10.0, sigma=8.0, truncate=[1.0, 30.0])
    y = assembly_device_worlds(io_load_device(d), 4000, 0, variation="off", thermal_hook=None).world["dark"]
    assert y.min() >= 1.0 and y.max() <= 30.0


def test_lag_bound_without_hook_and_without_far_keys():
    """Setup-only and full thermal assembly give the same optical lag gain when far-field data come from the table."""
    d = _mini_dict()
    for k in ("xt_far_um", "xt_tau_far_s"):
        del d["ring"]["thermal"][k]
    cfg = io_load_device(d)
    g_none = assembly_device_worlds(cfg, 2, 0, thermal_hook=None).diagnostics["selfheat_lag_gain"]
    g_hook = assembly_device_worlds(cfg, 2, 0).diagnostics["selfheat_lag_gain"]
    assert 0 < g_none < SELFHEAT_LAG_GAIN_MAX and 0 < g_hook < SELFHEAT_LAG_GAIN_MAX
    assert g_none == g_hook


def test_lightmatter_2026_crosstalk_tau_uses_each_rings_radius():
    """physics_thermal review (2026-10-16): realize passes each ring's r_ref to the interim model, whose crosstalk
    law takes the heat-source-to-victim distance (centre distance less the ring radii; thermal notes,
    docs/research/04_THERMAL_AND_CONTROL.md, section 2.5). lightmatter_2026_eight_ring_transmitter nominal:
    the nearest neighbour at the 50 um pitch is 1.52 ms (2.85 ms with the centre distance), the own monitor PD at
    25 um 0.38 ms."""
    from mrm.plant import thermal
    cfg = io_load_device("lightmatter_2026_eight_ring_transmitter")
    p = assembly_device_worlds(cfg, 1, 0, uncertainty="nominal", variation="off")
    system = p.thermal.system
    r = p.optics.radius_m[0] * 1e6
    m = np.flatnonzero((system.lag_obs == system.ring_obs[0]) & (system.lag_src == system.heater_src[1]))
    assert system.taus_s[0, m[0]] == pytest.approx(float(thermal.physics_crosstalk_time_constant_s(50.0 - r[0] - r[1])), rel=1e-12)
    assert system.taus_s[0, m[0]] == pytest.approx(1.521e-3, rel=2e-3)
    m = np.flatnonzero((system.lag_obs == system.pd_obs[0]) & (system.lag_src == system.heater_src[0]))
    assert system.taus_s[0, m[0]] == pytest.approx(float(thermal.physics_crosstalk_time_constant_s(25.0 - r[0])), rel=1e-12)


@pytest.mark.parametrize("batch", [True, np.bool_(False), 2.7])
def test_world_count_requires_an_integer_number_of_devices(cfg, batch):
    """Rounding the requested number of worlds changes which seeds and devices contribute to the result."""
    with pytest.raises(RealizeError, match="integer number of worlds"):
        assembly_device_worlds(cfg, batch, thermal_hook=None)


def test_a_sweep_and_a_fabrication_draw_respect_the_same_physical_limits(cfg):
    """A negative monitor responsivity would reverse the sign of photocurrent in that device."""
    path = "ring.monitor.responsivity_a_per_w"
    with pytest.raises(RealizeError, match=r"responsivity_a_per_w: world 1, element 0.*physical bounds"):
        assembly_device_worlds(cfg, 2, 7, grid={path: [0.95, -0.5]}, uncertainty="nominal", variation="off", thermal_hook=None)
    d = _mini_dict()
    d["variation"] = {path: {"level": "ring", "ring_sigma": 8.0, "truncate": False,
                             "provenance": "assumed", "generation": "none", "source": "TEST"}}
    with pytest.raises(RealizeError, match=r"responsivity_a_per_w: world.*physical bounds"):
        assembly_device_worlds(io_load_device(d), 8, 7, uncertainty="nominal", thermal_hook=None)


def test_non_finite_values_are_refused(cfg):
    with pytest.raises(RealizeError, match="non-finite|close"):
        assembly_device_worlds(cfg, 2, 0, grid={"ring.optics.q_loaded": [3800.0, float("nan")]}, thermal_hook=None)


def test_select_cuts_nested_thermal_objects(cfg):
    """Selecting world b is the B = 1 view everywhere, including the assembled ThermalSystem and ThermalInputs."""
    big = assembly_device_worlds(cfg, 5, 20)
    one = assembly_device_worlds(cfg, 1, 22)
    sel = big.helper_select_world(2)
    for name in ("taus_s", "res_k_per_w"):
        np.testing.assert_array_equal(getattr(sel.thermal.system, name), getattr(one.thermal.system, name))
    assert sel.thermal.system.helper_world_count == 1
    for tin in (sel.thermal.inputs, sel.thermal_inputs):
        np.testing.assert_array_equal(tin.z_heater_ring_k_per_w, one.thermal_inputs.z_heater_ring_k_per_w)
        assert all(np.asarray(v).shape[0] == 1 for v in tin.scales.values())
        assert all(v.shape == (1, 1) for v in tin.interim.values())
        assert tin.scaling_hypothesis == one.thermal_inputs.scaling_hypothesis
    assert sel.diagnostics["geometry_draws_nm"]["width"].shape == (1, cfg.helper_ring_count)
    with pytest.raises(IndexError):
        big.helper_select_world(5)


def test_one_world_names_only_its_own_thermal_hypothesis():
    """The batch can contain two thermal assumptions. A selected bank reports the one used for its time constants."""
    batch = assembly_device_worlds(io_load_device("lightmatter_2026_eight_ring_transmitter"), 8, 0, uncertainty="sample", variation="sample")
    hypotheses = batch.thermal_inputs.scaling_hypothesis
    assert len(set(hypotheses)) == 2
    for index, hypothesis in enumerate(hypotheses):
        selected = batch.helper_select_world(index)
        assert selected.thermal.system.meta["scaling_hypothesis"] == [hypothesis]
        np.testing.assert_array_equal(selected.thermal.system.taus_s[0], batch.thermal.system.taus_s[index])
    assert set(batch.thermal.system.meta["scaling_hypothesis"]) == set(hypotheses)


def test_thermal_hypotheses_are_switches_not_scales():
    """The uncertainty set of the design review names the hypotheses thermal.family and thermal.stack; under
    uncertainty.thermal they must act through their per-world switches, not be passed to ThermalScales (a RealizeError
    before)."""
    d = _mini_dict()
    d["uncertainty"]["thermal"]["family"] = {
        "kind": "hypothesis", "nominal": "inring", "provenance": "assumed", "generation": "none", "source": "TEST",
        "choices": {"inring": {"ring.thermal.family": "inring_noundercut"},
                    "metal": {"ring.thermal.family": "metal_above"}}}
    p = assembly_device_worlds(io_load_device(d), 16, 0)
    assert set(p.thermal_inputs.scales) == {"time_scale_fast", "time_scale_slow"}
    assert set(np.unique(p.thermal_inputs.family)) == {0, 2}
    np.testing.assert_array_equal(p.thermal_inputs.family[:, 0] == 2, p.world["thermal.family"] == 1)


@pytest.mark.parametrize("path", ["ring.junction.v_bi_v", "ring.junction.fill_fraction"])
def test_zero_junction_denominator_is_rejected_at_input_and_after_drawing_a_world(path):
    """A positive active length and built-in potential are required by the analytic junction response."""
    from mrm.params import ConfigError

    with pytest.raises(ConfigError, match=path):
        io_load_device(MINI, overrides={path: 0.0})
    cfg = io_load_device(MINI)
    with pytest.raises(RealizeError, match=path):
        assembly_device_worlds(cfg, batch=2, grid={path: [0.7, 0.0]}, variation="off", thermal_hook=None)


def test_nominal_electronics_keep_known_offsets_without_drawing_mismatch():
    """The fabrication seed matters for sampled converters and thermometers. The nominal device uses their mean."""
    from mrm.plant import sensing

    cfg = io_load_device("lightmatter_2026_eight_ring_transmitter", overrides={"ring.monitor.adc_offset_codes": 3,
                                           "variation.ring.monitor.adc_offset_codes.ring_sigma": 0.0})
    for mode in ("off", "sample"):
        pp = assembly_device_worlds(cfg, 2, {"device": [1000, 1001], "uncertainty": [2000, 2000]},
                     uncertainty="nominal", variation=mode, thermal_hook=None)
        hw = sensing.MonitorHw.assembly_monitor_from_plant(pp)
        np.testing.assert_array_equal(hw.pr[:, :, sensing.PR_OFFSET], 3.0)
        assert np.all(pp.monitor.input_noise_a_per_rt_hz > 0)
        for realized in (pp.heater.dac_bit_err_z, pp.heater.inl_bow_u, pp.temp_sensors.offset_k,
                         pp.temp_sensors.gain_error_frac, hw.pr[:, :, sensing.PR_INL_BOW]):
            if mode == "off":
                np.testing.assert_array_equal(realized, 0.0)
            else:
                assert np.any(realized[0] != realized[1])
        np.testing.assert_array_equal(hw.pw[:, sensing.PW_DNL], 0.0 if mode == "off" else 0.5)


def test_worlds_set_the_strength_and_speed_of_heat_reaching_the_monitor():
    """The preset's site cap and reference distances control the physical path from heater 0 to its monitor."""
    cfg = io_load_device("lightmatter_2026_eight_ring_transmitter", overrides={"ring.thermal.site_max_frac": 1.0})
    grid = {"ring.thermal.site_max_frac": [.02, .09], "ring.thermal.site_ref_um": [60.0, 30.0],
            "ring.thermal.xt_dist_ref_um": [60.0, 120.0]}
    batch = assembly_device_worlds(cfg, 2, 0, grid=grid, uncertainty="nominal", variation="off")
    heat = batch.thermal.system
    path = (heat.lag_src == heat.heater_src[0]) & (heat.lag_obs == heat.pd_obs[0])
    assert path.sum() == 1
    # At 25 um the inverse-distance estimate is .03 * reference_distance / 25, capped at the device limit.
    gain = heat.res_k_per_w[:, path].sum(axis=1) / batch.thermal.z_heater_ring_k_per_w[:, 0]
    np.testing.assert_allclose(gain, [.02, .036], rtol=1e-12)
    # Heat diffuses from the ring edge to the PD. The preset's 100 us floor limits the faster device.
    gap_um = 25.0 - batch.optics.radius_m[:, 0] * 1e6
    tau_s = np.maximum(100e-6, 4.1e-3 * (gap_um / np.array([60.0, 120.0])) ** 2)
    np.testing.assert_allclose(heat.taus_s[:, path].ravel(), tau_s, rtol=1e-12)
    for index in range(2):
        single = assembly_device_worlds(cfg, 1, index, grid={key: [values[index]] for key, values in grid.items()},
                         uncertainty="nominal", variation="off")
        np.testing.assert_array_equal(heat.res_k_per_w[index], single.thermal.system.res_k_per_w[0])
        np.testing.assert_array_equal(heat.taus_s[index], single.thermal.system.taus_s[0])


@pytest.mark.parametrize("rows", [[], [{"name": "probe", "attach": "die"}]])
def test_thermometer_channels_match_the_physical_converters_on_a_custom_device(rows):
    """The recorder, controller and physical thermometer must agree on the sensor list, code scale and timing."""
    from mrm.control.api import ControllerSpec
    from mrm.plant.sensing import TempSensorsHw

    record = _mini_dict()
    record["temp_sensors"]["value"] = rows
    cfg = io_load_device(record)
    world = assembly_device_worlds(cfg, batch=2, uncertainty="nominal", variation="off")
    spec = ControllerSpec.assembly_from_config(cfg, n_batch=2)
    physical = TempSensorsHw.assembly_temperature_hardware_from_plant(world)
    assert world.temp_sensors.names == tuple(sensor.name for sensor in spec.temp_sensors)
    assert physical.S == len(rows)
    assert set(name for name in spec.channels if name.startswith("temp.")) == {"temp." + r["name"] for r in rows}
    if rows:
        channel = spec.channels["temp.probe"]
        assert channel.scale == 0.0625 and channel.offset == -40.0
        np.testing.assert_equal(world.temp_sensors.resolution_k, np.full((2, 1), channel.scale))
        np.testing.assert_allclose(world.temp_sensors.code_zero_k, [273.15 + channel.offset])
        assert int(physical.period_ticks[0]) == spec.temp_sensors[0].period_ticks == 1000
        np.testing.assert_equal(physical.latency_ticks, np.full((2, 1), spec.temp_sensors[0].latency_ticks))
        assert int(physical.code_max[0]) == channel.max == 4095
