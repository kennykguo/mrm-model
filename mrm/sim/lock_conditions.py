# Static optical, data and heater calculations for a candidate operating point.
from __future__ import annotations

import math

import numpy as np

from mrm.sim import kernel

# the data-path signals of solve_locked_steady_state's `data_state` (the scenario signals data.<key>)
DATA_STATE_KEYS = ("driver_enable", "swing_scale", "transition_density", "ones_density")


# outputs of mrm.plant.phase.physics_evaluate_ring_optical_inputs, each (N, L) - ring n at line l, for the NRZ levels 0 and 1.
# phi0 / phi1 - round-trip phase (rad) - a0 / a1 - round-trip amplitude transmission - e0 / e1 (eta) - the fraction of the ring loss that is absorbed (heat) - k2t / k2d - through and drop power coupling K^2 at the line - trt - round-trip group delay of level 0 (s).
_OPTICS_OUT_KEYS = ("phi0", "phi1", "a0", "a1", "e0", "e1", "k2t", "k2d", "trt")


# broadcast data-state inputs to `(B, N)` and compare them with traffic on.
# enable values at least 0.5 turn the driver on.
# clip ones density to zero through one, matching the kernel.
# `differs` marks worlds needing a second heat solve.
def _data_state_arrays(
    data_state,
    B: int,
    N: int,
    transition_density_cfg: np.ndarray,
) -> dict:
    given = dict(data_state or {})
    bad = sorted(set(given) - set(DATA_STATE_KEYS))
    if bad:
        raise ValueError(f"solve_locked_steady_state data_state keys must be among {DATA_STATE_KEYS}, got {bad}")
    ones = np.ones((B, N))
    default = {"driver_enable": ones, "swing_scale": ones, "transition_density": transition_density_cfg[:, None] * ones,
               "ones_density": 0.5 * ones}
    out = {}
    for k in DATA_STATE_KEYS:
        out[k] = np.broadcast_to(np.asarray(given.get(k, default[k]), float), (B, N)).copy()
    out["driver_enable"] = (out["driver_enable"] >= 0.5).astype(float)
    out["ones_density"] = np.clip(out["ones_density"], 0.0, 1.0)
    out["differs"] = np.zeros(B, bool)
    for k in DATA_STATE_KEYS:
        out["differs"] |= np.any(out[k] != default[k], axis=1)
    return out


# solve a bank's heat balance in its data state at the traffic-on target detuning.
# apply scaled junction swing and weight optics by ones density.
# compute that state's junction and driver heat.
# retain the single-pass bus and DC thermal map.
# iterate from the supplied temperatures.
# return absorbed power, heater power, ring temperature, and heater temperature, each with N values.
def _hold_in_data_state(
    data_arrays,
    b,
    N,
    L,
    v_bias,
    swing_b,
    level_b,
    rp,
    v_grid,
    dneff_tab,
    alpha_tab,
    cap_tab,
    rs_tab,
    lam_b,
    t_amb_k,
    t_ring_k,
    t_heater_k,
    det_m,
    phi_lock,
    m_up,
    bus_order,
    ring_to_line,
    bus_t2_b,
    p_chip_b,
    ring_fn,
    rb_fn,
    thermal_sys,
    gain_b,
    ring_obs,
    heater_obs,
    junction_src,
    driver_src,
    pp,
    iterations,
):
    from mrm.plant import electrical, phase
    driver_enable = data_arrays["driver_enable"][b]
    transition_density = data_arrays["transition_density"][b]
    ones_density = data_arrays["ones_density"][b]
    v_lo, v_hi, nrz_flags = np.zeros(N), np.zeros(N), np.zeros(N, np.int8)
    electrical.physics_binary_voltage_levels_row(np.full(N, v_bias), swing_b * data_arrays["swing_scale"][b], level_b,
                              electrical.JUNCTION_GRID_V_MIN, electrical.JUNCTION_GRID_V_MAX, v_lo, v_hi, nrz_flags)
    t_ring_k = np.array(t_ring_k, float)
    t_heater_k = np.array(t_heater_k, float)
    p_abs_w = np.zeros(N)
    p_heater_w = np.zeros(N)
    lam_line_m = np.ascontiguousarray(lam_b)
    bitrate = float(np.nan_to_num(pp.datapath.bitrate_hz[b, 0]))
    r_out = np.nan_to_num(np.asarray(pp.datapath.driver_output_resistance_ohm[b]))
    p_static = np.nan_to_num(np.asarray(pp.datapath.driver_static_power_w[b]))
    e_tr = np.nan_to_num(np.asarray(pp.datapath.driver_energy_per_transition_j[b]))
    z_heater = gain_b[np.ix_(ring_obs, thermal_sys.heater_src)]       # heater -> ring, K/W
    for _ in range(iterations):
        optics_outputs = {k: np.zeros((N, L)) for k in _OPTICS_OUT_KEYS}
        shift, c_junction, r_series, junction_flags = (np.zeros((N, 2)), np.zeros((N, 2)), np.zeros((N, 2)),
                                                       np.zeros(N, np.int8))
        phase.physics_evaluate_ring_optical_inputs(rp, lam_line_m, t_ring_k, t_heater_k, v_lo, v_hi, v_grid, dneff_tab, alpha_tab, cap_tab,
                              rs_tab, optics_outputs["phi0"], optics_outputs["phi1"], optics_outputs["a0"],
                                  optics_outputs["a1"], optics_outputs["e0"], optics_outputs["e1"],
                              optics_outputs["k2t"], optics_outputs["k2d"], optics_outputs["trt"], shift,
                                  c_junction, r_series, junction_flags)
        p_bus_w = p_chip_b.copy()
        t_target_k = np.zeros(N)
        for q in range(N):
            n = int(bus_order[q])
            l = int(ring_to_line[n])
            p_bus_w *= bus_t2_b[n]
            dphi = optics_outputs["phi1"][n, l] - optics_outputs["phi0"][n, l]
            level_zero = ring_fn(np.array([phi_lock[n] - 0.5 * dphi]), optics_outputs["k2t"][n, l],
                optics_outputs["k2d"][n, l], optics_outputs["a0"][n, l],
                           optics_outputs["trt"][n, l], rb=rb_fn(n))
            level_one = ring_fn(np.array([phi_lock[n] + 0.5 * dphi]), optics_outputs["k2t"][n, l],
                optics_outputs["k2d"][n, l], optics_outputs["a1"][n, l],
                           optics_outputs["trt"][n, l], rb=rb_fn(n))
            ones_fraction = float(ones_density[n])
            p_abs_w[n] = p_bus_w[l] * ((1.0 - ones_fraction) * optics_outputs["e0"][n, l] * float(level_zero.p_loss[0])
                                       + ones_fraction * optics_outputs["e1"][n, l] * float(level_one.p_loss[0]))
            dlam_dt = rp[n, phase.RING_PARAMETER_COLUMN_THERMAL_TUNING_SLOPE] * (1 + rp[n, phase.RING_PARAMETER_COLUMN_RELATIVE_THERMAL_TUNING_CURVATURE] * (t_ring_k[n] - rp[n, phase.RING_PARAMETER_COLUMN_TUNING_EXPANSION_TEMPERATURE]))
            d_now = kernel.physics_resonance_detuning(rp[n], lam_b[l], 0.5 * (shift[n, 0] + shift[n, 1]), float(m_up[n]))
            t_target_k[n] = t_ring_k[n] + (det_m[n] - d_now) / dlam_dt
            p_bus_w[l] *= (1.0 - ones_fraction) * float(level_zero.physics_through_port_power[0]) + ones_fraction * float(level_one.physics_through_port_power[0])
        src_w = np.zeros(thermal_sys.helper_source_count)
        src_w[thermal_sys.wg_src] = p_abs_w
        p_junction_w, p_driver_w = np.zeros(N), np.zeros(N)
        c_swing = np.zeros(N)
        electrical.physics_effective_swing_capacitance_row(v_lo, v_hi, v_grid, cap_tab, rp[:, phase.RING_PARAMETER_COLUMN_JUNCTION_FILL_FRACTION],
                                                  rp[:, phase.RING_PARAMETER_COLUMN_ROUND_TRIP_LENGTH], c_swing)
        electrical.physics_switching_heat_row(c_swing, v_hi - v_lo, bitrate, np.ascontiguousarray(transition_density),
                                          np.ascontiguousarray(driver_enable), 0.5 * (r_series[:, 0] + r_series[:, 1]),
                                          r_out, p_static, e_tr, 0, p_junction_w, p_driver_w)
        for n in range(N):
            if junction_src.size > n and junction_src[n] >= 0:
                src_w[junction_src[n]] = p_junction_w[n]
            if driver_src.size > n and driver_src[n] >= 0:
                src_w[driver_src[n]] = p_driver_w[n]
        dt_heater_k = t_target_k - t_amb_k - gain_b[ring_obs] @ src_w
        p_heater_w = np.linalg.solve(z_heater, dt_heater_k)
        src_w[thermal_sys.heater_src] = p_heater_w
        t_obs_k = t_amb_k + gain_b @ src_w
        t_ring_k = t_obs_k[ring_obs]
        t_heater_k = t_obs_k[heater_obs]
    return (
        p_abs_w,
        p_heater_w,
        t_ring_k,
        t_heater_k,
    )


# return power in W, voltage in V, and current in A before supply droop.
# use the static heater driver law with DAC errors and resistance at t_heater_k.
# the thermal state already includes heating, so pass zero extra self-heating gain.
def _heater_drive(
    heater_params,
    b,
    n,
    code,
    t_heater_k,
) -> tuple[
    float,
    float,
    float,
]:
    from mrm.plant import electrical
    law = int(heater_params.law[b if heater_params.law.shape[0] > 1 else 0])
    bit_errors = heater_params.bit_err_lsb[min(b, heater_params.bit_err_lsb.shape[0] - 1)]
    bows = heater_params.inl_bow_lsb[min(b, heater_params.inl_bow_lsb.shape[0] - 1)]
    drive = np.array([electrical.physics_normalized_dac_drive(
        int(code), heater_params.bits, bit_errors[min(n, len(bit_errors) - 1)], bows[min(n, len(bows) - 1)],
    )])
    power_w = np.zeros(1)
    voltage_v = np.zeros(1)
    current_a = np.zeros(1)
    resistance_ohm = np.zeros(1)
    flags = np.zeros(1, np.int8)

    # the value of ring n in world b of a per-world, per-ring or scalar parameter, as a (1,) array.
    def row(a):
        a = np.asarray(a, float)
        a = a[min(b, a.shape[0] - 1)] if a.ndim == 2 else a
        return np.ascontiguousarray(a[n:n + 1] if a.size > 1 else a.reshape(1))
    electrical.solver_heater_power_row(drive, law, np.array([t_heater_k]), np.zeros(1), row(heater_params.r_cold_ohm),
                                row(heater_params.tcr_per_k), row(heater_params.tcr_ref_k),
                                row(heater_params.v_full_scale_v), row(heater_params.i_full_scale_a),
                                row(heater_params.p_full_scale_w), row(heater_params.compliance_v), power_w,
                                    voltage_v, current_a, resistance_ohm, flags)
    return (
        float(power_w[0]),
        float(voltage_v[0]),
        float(current_a[0]),
    )


# find the smallest code reaching p_w at the solved heater temperature.
# bisect the monotone static code-to-power map, including resistance temperature dependence.
# return NaN when maximum code cannot reach the requested power.
def _code_for_power(
    heater_params,
    b,
    n,
    p_w,
    t_heater_k,
):
    def power(code):
        return _heater_drive(heater_params, b, n, code, t_heater_k)[0]
    low_code, high_code = int(heater_params.code_lo), int(heater_params.code_hi)
    if power(high_code) < p_w:
        return math.nan
    if power(low_code) >= p_w:
        return float(low_code)
    while high_code - low_code > 1:
        mid_code = (low_code + high_code) // 2
        if power(mid_code) >= p_w:
            high_code = mid_code
        else:
            low_code = mid_code
    return float(high_code)
