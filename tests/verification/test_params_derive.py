"""Checks mrm.params.derive and the table tools: the nominal view, its diagnostics against hand calculations,
provenance propagation, and explain / table / diff / show.

Read this first
---------------
derive(cfg) realizes the nominal world (B = 1) and adds the diagnostics a reader checks first: the self-heating gain
and the bistability ratio, the lock and order-hop temperatures, the index weight against the materials ceiling, the
distance from each locked ring to the next order near another line (BND-1, the adjacent-order bound), and the
identifiable monitor and heater gains. Each test recomputes one of them by hand from the realized parameters. The
provenance of a derived value is the weakest provenance of its inputs.

"The design review" below means docs/research/07_DESIGN_CRITIQUE.md.
"""
import copy
import math
from pathlib import Path

import numpy as np
import pytest

from mrm.params.config import io_load_device, io_read_yaml
from mrm.params.derive import BISTABILITY_FACTOR, assembly_nominal_diagnostics
from mrm.params.table import packing_parameter_differences, packing_parameter_explanation, packing_device_inputs, packing_parameter_reference

MINI = Path(__file__).resolve().parents[1] / "data" / "mini.yaml"   # the small 4-ring test config
C0 = 299792458.0                                                     # m/s


def integrated_shift_from_reference(t, t0, s0, beta):
    """Independent integral of the measured linear tuning slope from its reference temperature."""
    delta_k = t - t0
    return s0 * delta_k * (1.0 + 0.5 * beta * delta_k)


@pytest.fixture(scope="module")
def cfg():
    return io_load_device(MINI)


@pytest.fixture(scope="module")
def derived(cfg):
    return assembly_nominal_diagnostics(cfg, thermal_hook=None)


def test_nominal_view_is_b1(derived):
    assert derived.params.batch == 1
    assert derived.params.diagnostics["uncertainty_mode"] == "nominal"
    assert derived.params.diagnostics["variation_mode"] == "off"


def test_self_heating_gain_uses_local_slope_and_optical_thermal_resistance(derived):
    t = derived.params.thermal
    delta_k = t.t_ring_lock_k[0] - t.dlambda_dt_t0_k[0]
    local_slope = t.dlambda_dt_s0_m_per_k[0] * (1 + t.dlambda_dt_beta_per_k[0] * delta_k)
    # In the mini preset, an absorbed optical watt heats the ring 1.5 times as much as a heater watt.
    want = local_slope * t.z_heater_ring_k_per_w[0] * 1.5 * 1e9    # pm/mW
    np.testing.assert_allclose(derived.diagnostics["self_heating_gain_pm_per_mw"], want, rtol=1e-12)


def test_bistability_ratio_by_hand(derived):
    p = derived.params
    opt = p.optics
    w = 2 * math.pi * C0 / opt.lambda_res_cold_m[0]
    ki, kt, kd = w / opt.q_intrinsic[0], w / opt.q_through[0], w / opt.q_drop[0]
    pin = 10 ** ((10.0 - 6.0) / 10) * 1e-3                # 10 dBm laser, 6 dB chip loss
    pabs = opt.heat_fraction[0] * 4 * kt * ki / (ki + kt + kd) ** 2 * pin
    g = p.thermal.self_heating_gain_m_per_w[0]
    fwhm = opt.lambda_res_cold_m[0] / opt.q_loaded[0]
    np.testing.assert_allclose(derived.diagnostics["bistability_ratio"], g * pabs / (BISTABILITY_FACTOR * fwhm),
                               rtol=1e-12)
    assert BISTABILITY_FACTOR == pytest.approx(0.7698, abs=1e-4)
    # the design review's estimate: at +4 dBm near critical coupling the ring sits 3 to 7 times above the threshold
    assert 3.0 < derived.diagnostics["bistability_ratio"].min() < 7.0
    np.testing.assert_allclose(derived.diagnostics["p_in_ring_dbm"], 4.0)


def test_lock_and_hop_temperatures(derived):
    p = derived.params
    t, opt = p.thermal, p.optics
    s0, t0, beta = t.dlambda_dt_s0_m_per_k[0], t.dlambda_dt_t0_k[0, 0], t.dlambda_dt_beta_per_k[0, 0]
    tl = derived.diagnostics["t_ring_lock_c"] + 273.15
    shift = integrated_shift_from_reference(tl, t0, s0, beta) - integrated_shift_from_reference(opt.t_ref_k[0, 0], t0, s0, beta)
    np.testing.assert_allclose(shift, opt.resonance_offset_m[0], rtol=1e-12)
    # lock temperature: ~132 degC under H_solver for the 7.6 nm offset (checked), against 113 degC under H86
    assert 125 < derived.diagnostics["t_ring_lock_c"].mean() < 135
    hop = derived.diagnostics["t_amb_order_hop_c"]
    assert np.all(hop < derived.diagnostics["t_ring_lock_c"]) and np.all(hop > 25.0)


def test_h86_lock_temperature_and_index_weight():
    cfg86 = io_load_device(MINI, alts={"uncertainty.thermo_optic": "H86"})
    d86 = assembly_nominal_diagnostics(cfg86, thermal_hook=None)
    assert d86.diagnostics["t_ring_lock_c"].mean() == pytest.approx(25 + 7.6 / 0.086, abs=0.5)   # ~113 degC
    assert np.all(d86.diagnostics["index_weight_ratio"] > 1.0)        # 86 pm/K exceeds the materials ceiling
    assert any("ceiling" in w for w in d86.warnings)


def test_index_weight_below_ceiling_under_h_solver(derived):
    r = derived.diagnostics["index_weight_ratio"]
    assert np.all(r < 1.0) and np.all(r > 0.8)
    np.testing.assert_allclose(derived.diagnostics["index_weight_ceiling"],
                               derived.params.optics.n_g[0] / 3.69, rtol=0.01)      # n_g,Si ~ 3.69 at 1310 nm


def test_next_order_distance(derived):
    """BND-1 diagnostic from the plant's phase model: every other order of a ring locked on its own line sits
    where the cold phase curve, translated by the lock shift, puts it. Checked against the kernel's independent order
    solve (mrm.sim.kernel.solver_cold_phase_coordinate, exact derivative). Before the physics_optics review the diagnostic used
    the ideal comb f_line + k FSR (here [600, 1000, 1000, 600] GHz: 4 lines at -600, -200, 200, 600 GHz, FSR
    1.8 THz), which leaves out the lock shift's squeeze of the comb and the dispersion."""
    from mrm.plant import phase
    from mrm.sim import kernel
    p = derived.params
    phs = phase.PhaseParams.packing_ring_phase_parameters(p)
    f = np.asarray(p.laser.line_freq_hz)[0]
    want = []
    for n in range(p.n_rings):
        rp = phs.ring[0, n]
        a = int(p.layout.ring_to_line[n])
        lam_res = rp[phase.RP_LAM_RES]
        m = round(rp[phase.RP_N_EFF] * rp[phase.RP_LEN] / lam_res)
        shift = C0 / f[a] - lam_res
        fsr_m = lam_res ** 2 * p.optics.fsr_hz[0, n] / C0
        best = math.inf
        for k in (-2, -1, 1, 2):                         # span 1.2 THz < FSR: orders +-1, +-2
            x = kernel.solver_cold_phase_coordinate(rp, lam_res - k * fsr_m, float(m + k))
            best = min(best, float(np.min(np.abs(C0 / (x + shift) - np.delete(f, a)))))
        want.append(best / 1e9)
    np.testing.assert_allclose(derived.diagnostics["next_order_distance_ghz"], want, rtol=1e-9)
    assert np.max(np.abs(derived.diagnostics["next_order_distance_ghz"] - [600, 1000, 1000, 600])) > 1.0


@pytest.mark.parametrize("preset", ["lightmatter_2026_eight_ring_transmitter", "lightmatter_2026_eight_ring_transmitter_resonance_spacing_1_53_thz", "lightmatter_2026_eight_ring_transmitter_resonance_spacing_1_47_thz"])
def test_next_order_distance_is_the_bnd1_replica(preset):
    """derive's next_order_distance_fwhm is the BND-1 replica's distance (mrm.validation.replicas.
    physics_adjacent_order_penalty: the plant's comb, each order's FWHM) for the nominal world, per ring and as the bank
    minimum, and its warning follows the 2 FWHM threshold. Before the physics_optics review derive published 3.37
    FWHM for lightmatter_2026_eight_ring_transmitter (replica 2.79), 1.17 for lightmatter_2026_eight_ring_transmitter_resonance_spacing_1_53_thz (1.33) and 2.16-2.19 for lightmatter_2026_eight_ring_transmitter_resonance_spacing_1_47_thz (1.68, a soft fail
    for which derive gave no warning)."""
    replicas = pytest.importorskip("mrm.validation.replicas")
    dd = assembly_nominal_diagnostics(io_load_device(preset))
    got = dd.diagnostics["next_order_distance_fwhm"]
    rep = replicas.physics_adjacent_order_penalty(preset, batch=1)
    assert float(got.min()) == pytest.approx(rep.value, rel=1e-8)
    per_ring = {}
    for row in rep.detail["rows"]:                     # the 16 closest (ring, order) pairs
        per_ring[row["ring"]] = min(per_ring.get(row["ring"], math.inf), row["distance_fwhm"])
    for ring, v in per_ring.items():
        assert float(got[ring]) == pytest.approx(v, rel=1e-8), ring
    assert any("BND-1" in w for w in dd.warnings) == (rep.value < 2.0)


def test_identifiable_block(derived):
    p = derived.params
    # 16-bit ADC: the 40 uA full scale reads code 65535 (2^16 - 1)
    np.testing.assert_allclose(derived.diagnostics["monitor_codes_per_uw_at_drop"], 0.95 * 65535 / 40e-6 * 1e-6,
                               rtol=1e-12)
    np.testing.assert_allclose(derived.diagnostics["fwhm_pm"], p.optics.lambda_res_cold_m[0] / 3800 * 1e12)
    np.testing.assert_allclose(derived.diagnostics["disturbance_pm_per_k"], p.thermal.s_lock_m_per_k[0] * 1e12)
    # voltage drive: dP/dcode = 2 V_fs^2 c / ((2^bits - 1)^2 R), the ideal transfer c/(2^bits - 1) of
    # mrm.plant.electrical.physics_normalized_dac_drive
    grid = derived.diagnostics["heater_code_grid"]
    heater_w_per_code = 2 * 1.6 ** 2 * grid[:, None] / (65535.0 ** 2 * 45.4)
    local_slope = p.thermal.s_lock_m_per_k[0] * p.thermal.z_heater_ring_k_per_w[0]
    want = heater_w_per_code * local_slope * 1e12
    np.testing.assert_allclose(derived.diagnostics["heater_pm_per_code"], want, rtol=1e-12)


def test_monitor_codes_per_uw_is_the_plant_monitor_gain(derived):
    """The diagnostic uses the plant's ADC LSB, full scale / (2^bits - 1): it equals the small-signal gain of the
    plant's monitor (MonitorHw.physics_optical_to_code_gain) times 1e-6, not 2^bits / (2^bits - 1) higher."""
    from mrm.plant.sensing import MonitorHw
    plant_gain = MonitorHw.assembly_monitor_from_plant(derived.params).physics_optical_to_code_gain()[0] * 1e-6
    np.testing.assert_allclose(derived.diagnostics["monitor_codes_per_uw_at_drop"], plant_gain, rtol=1e-12)


def test_provenance_propagates_weakest(derived):
    # efficiency = FSR_lambda/P_FSR: the FSR is the given fsr_thz (printed; R was solved from it and n_g), P_FSR is
    # printed (so the efficiency inherits the FSR hypothesis). Without ring.heater.p_fsr_ref_wavelength_nm the
    # FSR_lambda is taken at the ring's line, which comes from the channel plan: mini's n_lines is assumed.
    # The radius depends on n_g (inferred).
    from mrm.params.derive import helper_value_evidence
    cfg = io_load_device(MINI)
    assert helper_value_evidence("derived.optics.fsr_hz", cfg, derived.params.derivations) == "printed"
    assert helper_value_evidence("derived.optics.lambda_line_m", cfg, derived.params.derivations) == "assumed"
    assert helper_value_evidence("ring.heater.efficiency_nm_per_mw", cfg, derived.params.derivations) == "assumed"
    ref = io_load_device(MINI, overrides={"ring.heater.p_fsr_ref_wavelength_nm": 1309.5})   # override: tagged 'override'
    dr = assembly_nominal_diagnostics(ref)
    assert helper_value_evidence("ring.heater.efficiency_nm_per_mw", ref, dr.params.derivations) == "override"
    assert helper_value_evidence("ring.geometry.radius_um", cfg, derived.params.derivations) == "inferred"
    assert helper_value_evidence("ring.optics.q_intrinsic", cfg, derived.params.derivations) == "assumed"
    assert derived.provenance["bistability_ratio"] == "assumed"
    assert derived.provenance["fsr_thz"] == "printed"
    # an FSR solved from n_g (inferred) and a printed radius inherits the weaker of the two
    m = copy.deepcopy(io_read_yaml(MINI.read_text()))
    m["ring"]["geometry"]["radius_um"] = {"value": 7.5, "provenance": "printed", "generation": "LIGHTMATTER_2025",
                                          "source": "LM-T"}
    m["ring"]["optics"]["fsr_thz"] = {"value": None, "provenance": "derived"}
    del m["uncertainty"]["fsr"]
    cfg2 = io_load_device(m)
    der = assembly_nominal_diagnostics(cfg2, thermal_hook=None).params.derivations
    assert helper_value_evidence("derived.optics.fsr_hz", cfg2, der) == "inferred"
    # the efficiency (FSR_lambda at the line) also carries mini's line plan (n_lines assumed)
    assert helper_value_evidence("ring.heater.efficiency_nm_per_mw", cfg2, der) == "assumed"


def test_explain_chain(cfg):
    text = packing_parameter_explanation(cfg, "ring.heater.efficiency_nm_per_mw", thermal_hook=None)
    assert "R2_heater_efficiency" in text and "ring.heater.p_fsr_mw = 25.45" in text and "printed" in text
    assert "R3_geometry" in text and "printed (weakest input)" in text and "ring.optics.fsr_thz = 1.8" in text
    assert "inferred (weakest input)" in packing_parameter_explanation(cfg, "ring.geometry.radius_um", thermal_hook=None)
    leaf = packing_parameter_explanation(cfg, "ring.thermal.dlambda_dt_pm_per_k")
    assert "alternative H86" in leaf and "uncertainty.thermo_optic" in leaf and "chain:" in leaf
    assert "bistability_ratio" in packing_parameter_explanation(cfg, "bistability_ratio", thermal_hook=None)
    assert "hypothesis" in packing_parameter_explanation(cfg, "uncertainty.thermo_optic")


def test_table_is_deterministic(cfg):
    t1 = packing_parameter_reference(cfg, thermal_hook=None)
    t2 = packing_parameter_reference(io_load_device(MINI), thermal_hook=None)
    assert t1 == t2
    for section in ("## Supplied device properties", "## Values calculated for the nominal device", "## Physical checks on the nominal device", "## Uncertainty", "## Variation",
                    "## Textbook comparison"):
        assert section in t1
    assert "REF.dLambdaDT_pmK" in t1


def test_diff_and_show(cfg):
    other = io_load_device(MINI, overrides={"ring.optics.q_loaded": 4000}, alts={"uncertainty.thermo_optic": "H86"})
    text = packing_parameter_differences(cfg, other)
    assert "~ ring.optics.q_loaded: 3800 [read-off] -> 4000 [override]" in text
    assert "alt=H86" in text
    assert packing_parameter_differences(cfg, io_load_device(MINI)) == ""
    assert "ring.heater.p_fsr_mw = 25.45 mw  [printed, LIGHTMATTER_2025, LM-T]" in packing_device_inputs(cfg)


def test_format_distinguishes_reproducible_seeds_above_double_precision():
    from mrm.params.table import packing_display_value

    first = 2**53
    assert packing_display_value([first, first + 1]) == f"[{first}, {first + 1}]"
    assert packing_display_value([first, first]) == f"{first} (x2)"


def test_comparing_world_distributions_names_the_changed_bound():
    data = io_read_yaml(MINI.read_text())
    before = io_load_device(data)
    data["uncertainty"]["q_loaded"]["high"] -= 3
    after = io_load_device(data)
    change = packing_parameter_differences(before, after)
    assert "~ uncertainty.q_loaded.high:" in change
    assert str(data["uncertainty"]["q_loaded"]["high"]) in change


def test_order_hop_margin_reports_each_ring_independently(derived):
    from dataclasses import replace
    from mrm.params.inspection.evidence import Derived
    from mrm.params.inspection.heating import assembly_heating_diagnostics

    # At very high input power on one line, the inferred heating displacement exceeds the measured tuning range.
    # The other rings retain exactly the original finite margins.
    device = derived.params
    powers = device.laser.power_w.copy()
    powers[0, device.layout.ring_to_line[0]] = 1e6
    view = Derived(replace(device, laser=replace(device.laser, power_w=powers)))
    assembly_heating_diagnostics(view)
    result = view.diagnostics["t_amb_order_hop_c"]
    assert np.isnan(result[0]) and np.isfinite(result[1:]).all()
    np.testing.assert_array_equal(result[1:], derived.diagnostics["t_amb_order_hop_c"][1:])
    assert any("ring 0" in warning and "tuning" in warning for warning in view.warnings)
