# Static optical, data and heater calculations for a candidate operating point.
from __future__ import annotations

from collections.abc import Callable, Mapping
import math
from typing import Any

import numpy as np
from numpy.typing import NDArray

from mrm.sim import kernel
from mrm.params.realize import PlantParams
from mrm.plant.electrical import HeaterDriverParams
from mrm.plant.thermal import ThermalSystem

# the data-path signals of solver_locked_steady_state's `data_state` (the scenario signals data.<key>)
DATA_STATE_KEYS = ("driver_enable", "swing_scale", "transition_density", "ones_density")


# outputs of mrm.plant.phase.physics_evaluate_ring_optical_inputs, each (N, L) - ring n at line l, for the NRZ levels 0 and 1.
# phi0 / phi1 - round-trip phase (rad) - a0 / a1 - round-trip amplitude transmission - e0 / e1 (eta) - the fraction of the ring loss that is absorbed (heat) - k2t / k2d - through and drop power coupling K^2 at the line - trt - round-trip group delay of level 0 (s).
_OPTICS_OUT_KEYS = ("phi0", "phi1", "a0", "a1", "e0", "e1", "k2t", "k2d", "trt")


# broadcast data-state inputs to `(B, N)` and compare them with traffic on.
# enable values at least 0.5 turn the driver on.
# clip ones density to zero through one, matching the kernel.
# `differs` marks worlds needing a second heat solve.
# axes - B = worlds, N = rings.
def _helper_broadcast_data_state(
    data_state: Mapping[str, Any] | None,  # data_state = data_state (1) - driver_enable, swing_scale, transition_density and ones_density, each broadcast to (B, N), or None for traffic on - type Mapping[str, Any] | None
    B: int,  # B = B (1) - number of worlds - type int scalar
    N: int,  # N = N (1) - rings per world - type int scalar
    transition_density_cfg: np.ndarray,  # transition_density_cfg = p_tr (1) - configured transition probability per bit of each world - type float ndarray, shape (B,)
) -> (
    dict  # return = data_arrays (1) - the four data signals as float arrays of shape (B, N) and the differs mask of shape (B,) - type dict
):
    given = dict(data_state or {})
    # keys outside DATA_STATE_KEYS name no scenario data signal.
    bad = sorted(set(given) - set(DATA_STATE_KEYS))
    # only the four scenario data signals can describe the data state.
    if bad:
        raise ValueError(f"solve_locked_steady_state data_state keys must be among {DATA_STATE_KEYS}, got {bad}")
    ones = np.ones((B, N))
    # the default is traffic on with nominal swing and balanced ones.
    default = {"driver_enable": ones, "swing_scale": ones, "transition_density": transition_density_cfg[:, None] * ones,
               "ones_density": 0.5 * ones}
    out = {}
    # a signal that is not given takes its traffic-on default.
    for k in DATA_STATE_KEYS:
        out[k] = np.broadcast_to(np.asarray(given.get(k, default[k]), float), (B, N)).copy()
    out["driver_enable"] = (out["driver_enable"] >= 0.5).astype(float)
    out["ones_density"] = np.clip(out["ones_density"], 0.0, 1.0)
    out["differs"] = np.zeros(B, bool)
    # a world differs when any ring's signal departs from traffic on.
    for k in DATA_STATE_KEYS:
        out["differs"] |= np.any(out[k] != default[k], axis=1)
    return out


# solve a bank's heat balance in its data state at the traffic-on target detuning.
# apply scaled junction swing and weight optics by ones density.
# compute that state's junction and driver heat.
# retain the single-pass bus and DC thermal map.
# iterate from the supplied temperatures.
# return absorbed power, heater power, ring temperature, and heater temperature, each with N values.
# axes - B = worlds, G = junction voltage grid points, L = laser lines, N = rings, O = thermal observers, S = thermal sources.
def _solver_data_state_heat_balance(
    data_arrays: dict,  # data_arrays = data_arrays (1) - the four data signals of shape (B, N) and the differs mask of shape (B,) from _helper_broadcast_data_state - type dict
    b: int,  # b = b (1) - world index - type int scalar
    N: int,  # N = N (1) - rings per world - type int scalar
    L: int,  # L = L (1) - laser lines per world - type int scalar
    v_bias: float,  # v_bias = V_bias (V) - DC reverse bias of every ring - type float scalar
    swing_b: NDArray[np.float64],  # swing_b = V_pp (V) - traffic-on peak-to-peak data swing of each ring - type float64 ndarray, shape (N,)
    level_b: int,  # level_b = mode (1) - centered or one-sided voltage levels - type int scalar
    rp: NDArray[np.float64],  # rp = R_ring (mixed units) - packed RP_* parameters, one row per ring - type float64 ndarray, shape (N, RING_PARAMETER_COLUMN_COUNT)
    v_grid: NDArray[np.float64],  # v_grid = V_grid (V) - junction reverse-bias grid - type float64 ndarray, shape (G,)
    dneff_tab: NDArray[np.float64],  # dneff_tab = Delta_n_eff (1) - junction effective-index changes on the bias grid - type float64 ndarray, shape (G,)
    alpha_tab: NDArray[np.float64],  # alpha_tab = alpha_FCA (1/m) - junction power-loss coefficients on the bias grid - type float64 ndarray, shape (G,)
    cap_tab: NDArray[np.float64],  # cap_tab = c_j (F/m) - junction capacitance per length on the bias grid - type float64 ndarray, shape (G,)
    rs_tab: NDArray[np.float64],  # rs_tab = r_s (ohm*m) - junction resistance-length products on the bias grid - type float64 ndarray, shape (G,)
    lam_b: NDArray[np.float64],  # lam_b = lambda_L (m) - vacuum laser line wavelengths - type float64 ndarray, shape (L,)
    t_amb_k: float,  # t_amb_k = T_ambient (K) - ambient temperature of this survey point - type float scalar
    t_ring_k: NDArray[np.float64],  # t_ring_k = T_ring (K) - starting ring temperatures - type float64 ndarray, shape (N,)
    t_heater_k: NDArray[np.float64],  # t_heater_k = T_heater (K) - starting heater-resistor temperatures - type float64 ndarray, shape (N,)
    det_m: NDArray[np.float64],  # det_m = Delta_lambda (m) - traffic-on lock detuning of each ring (mean resonance - line) - type float64 ndarray, shape (N,)
    phi_lock: NDArray[np.float64],  # phi_lock = phi_lock (rad) - mean phase of each ring's traffic-on lock point - type float64 ndarray, shape (N,)
    m_up: NDArray[np.int64],  # m_up = m (1) - resonance order index each ring locks on - type int64 ndarray, shape (N,)
    bus_order: np.ndarray,  # bus_order = q (1) - physical ring index at each bus position - type integer ndarray, shape (N,)
    ring_to_line: np.ndarray,  # ring_to_line = l (1) - laser line assigned to each ring - type integer ndarray, shape (N,)
    bus_t2_b: NDArray[np.float64],  # bus_t2_b = B_segment (1) - bus power transmission before each physical ring - type float64 ndarray, shape (N,)
    p_chip_b: NDArray[np.float64],  # p_chip_b = P_chip (W) - power of each line at the chip - type float64 ndarray, shape (L,)
    ring_fn: Callable,  # ring_fn = ring_response (mixed units) - settled exact ring field calculation that returns a RingResponse - type callable
    rb_fn: Callable,  # rb_fn = r_b (1) - backscatter coefficients of ring n, or None when they are all zero - type callable
    thermal_sys: ThermalSystem,  # thermal_sys = system (mixed units) - assembled thermal states, source maps, and observer maps - type ThermalSystem record
    gain_b: NDArray[np.float64],  # gain_b = Z_DC (K/W) - steady thermal resistance of each source-to-observer path in this world - type float64 ndarray, shape (O, S)
    ring_obs: NDArray[np.int64],  # ring_obs = o_ring (1) - thermal observer index of each ring - type int64 ndarray, shape (N,)
    heater_obs: NDArray[np.int64],  # heater_obs = o_heater (1) - thermal observer index of each heater - type int64 ndarray, shape (N,)
    junction_src: NDArray[np.int64],  # junction_src = s_junction (1) - thermal source of each ring's junction, -1 when absent - type int64 ndarray, shape (N,)
    driver_src: NDArray[np.int64],  # driver_src = s_driver (1) - thermal source of each ring's driver, -1 when absent - type int64 ndarray, shape (N,)
    pp: PlantParams,  # pp = parameters (mixed units) - realized optics, thermal, junction, layout, laser and data-path parameters - type PlantParams
    iterations: int,  # iterations = n_iter (1) - number of optics and heat-balance iterations - type int scalar
) -> tuple[
    NDArray[np.float64],  # return[0] = P_abs (W) - absorbed optical power of each ring in the data state - type float64 ndarray, shape (N,)
    NDArray[np.float64],  # return[1] = P_heater (W) - heater power that holds each ring at its target - type float64 ndarray, shape (N,)
    NDArray[np.float64],  # return[2] = T_ring (K) - ring temperatures after the last iteration - type float64 ndarray, shape (N,)
    NDArray[np.float64],  # return[3] = T_heater (K) - heater-resistor temperatures after the last iteration - type float64 ndarray, shape (N,)
]:
    from mrm.plant import electrical, phase
    driver_enable = data_arrays["driver_enable"][b]
    transition_density = data_arrays["transition_density"][b]
    ones_density = data_arrays["ones_density"][b]
    v_lo, v_hi, nrz_flags = np.zeros(N), np.zeros(N), np.zeros(N, np.int8)
    # apply scaled junction swing.
    electrical.physics_binary_voltage_levels_row(np.full(N, v_bias), swing_b * data_arrays["swing_scale"][b], level_b,
                              electrical.JUNCTION_GRID_V_MIN, electrical.JUNCTION_GRID_V_MAX, v_lo, v_hi, nrz_flags)
    # iterate from the supplied temperatures.
    t_ring_k = np.array(t_ring_k, float)
    t_heater_k = np.array(t_heater_k, float)
    p_abs_w = np.zeros(N)
    p_heater_w = np.zeros(N)
    lam_line_m = np.ascontiguousarray(lam_b)
    # driver parameters of this world for the data state's junction and driver heat.
    bitrate = float(np.nan_to_num(pp.datapath.bitrate_hz[b, 0]))
    r_out = np.nan_to_num(np.asarray(pp.datapath.driver_output_resistance_ohm[b]))
    p_static = np.nan_to_num(np.asarray(pp.datapath.driver_static_power_w[b]))
    e_tr = np.nan_to_num(np.asarray(pp.datapath.driver_energy_per_transition_j[b]))
    z_heater = gain_b[np.ix_(ring_obs, thermal_sys.heater_src)]       # heater -> ring, K/W
    # loss and coupling depend on temperature, so repeat the optics and heat balance.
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
        # ring by ring in bus order (the light of each line passes the earlier rings first)
        for q in range(N):
            n = int(bus_order[q])
            l = int(ring_to_line[n])
            # the bus segment before this ring
            p_bus_w *= bus_t2_b[n]
            # phase step between the two levels
            dphi = optics_outputs["phi1"][n, l] - optics_outputs["phi0"][n, l]
            # hold the traffic-on lock point - the two levels sit half a phase step either side of its mean phase phi_lock.
            level_zero = ring_fn(np.array([phi_lock[n] - 0.5 * dphi]), optics_outputs["k2t"][n, l],
                optics_outputs["k2d"][n, l], optics_outputs["a0"][n, l],
                           optics_outputs["trt"][n, l], rb=rb_fn(n))
            level_one = ring_fn(np.array([phi_lock[n] + 0.5 * dphi]), optics_outputs["k2t"][n, l],
                optics_outputs["k2d"][n, l], optics_outputs["a1"][n, l],
                           optics_outputs["trt"][n, l], rb=rb_fn(n))
            ones_fraction = float(ones_density[n])
            # weight optics by ones density - each level's ring loss times its absorbed fraction e0 / e1 (eta).
            p_abs_w[n] = p_bus_w[l] * ((1.0 - ones_fraction) * optics_outputs["e0"][n, l] * float(level_zero.p_loss[0])
                                       + ones_fraction * optics_outputs["e1"][n, l] * float(level_one.p_loss[0]))
            # the thermo-optic slope s(T) = s0 (1 + beta (T - T0)) (m/K)
            dlam_dt = rp[n, phase.RING_PARAMETER_COLUMN_THERMAL_TUNING_SLOPE] * (1 + rp[n, phase.RING_PARAMETER_COLUMN_RELATIVE_THERMAL_TUNING_CURVATURE] * (t_ring_k[n] - rp[n, phase.RING_PARAMETER_COLUMN_TUNING_EXPANSION_TEMPERATURE]))
            # d_now is the current mean detuning of the phase model's order-m resonance.
            d_now = kernel.physics_resonance_detuning(rp[n], lam_b[l], 0.5 * (shift[n, 0] + shift[n, 1]), float(m_up[n]))
            # invert the thermal tuning law locally using the slope at the current temperature.
            t_target_k[n] = t_ring_k[n] + (det_m[n] - d_now) / dlam_dt
            # the lock point passes this much of its own line, weighted by ones density.
            p_bus_w[l] *= (1.0 - ones_fraction) * float(level_zero.physics_through_port_power[0]) + ones_fraction * float(level_one.physics_through_port_power[0])
        src_w = np.zeros(thermal_sys.helper_source_count)
        src_w[thermal_sys.wg_src] = p_abs_w
        p_junction_w, p_driver_w = np.zeros(N), np.zeros(N)
        c_swing = np.zeros(N)
        # compute that state's junction and driver heat.
        electrical.physics_effective_swing_capacitance_row(v_lo, v_hi, v_grid, cap_tab, rp[:, phase.RING_PARAMETER_COLUMN_JUNCTION_FILL_FRACTION],
                                                  rp[:, phase.RING_PARAMETER_COLUMN_ROUND_TRIP_LENGTH], c_swing)
        electrical.physics_switching_heat_row(c_swing, v_hi - v_lo, bitrate, np.ascontiguousarray(transition_density),
                                          np.ascontiguousarray(driver_enable), 0.5 * (r_series[:, 0] + r_series[:, 1]),
                                          r_out, p_static, e_tr, 0, p_junction_w, p_driver_w)
        # place each ring's junction and driver heat on its thermal source.
        for n in range(N):
            # a junction source index of -1 means the ring has no junction heat source.
            if junction_src.size > n and junction_src[n] >= 0:
                src_w[junction_src[n]] = p_junction_w[n]
            # a driver source index of -1 means the ring has no driver heat source.
            if driver_src.size > n and driver_src[n] >= 0:
                src_w[driver_src[n]] = p_driver_w[n]
        # solve T_target - T_ambient = G_heater*P_heater + G_other*P_other.
        # include every ring so the solve accounts for thermal crosstalk.
        dt_heater_k = t_target_k - t_amb_k - gain_b[ring_obs] @ src_w
        p_heater_w = np.linalg.solve(z_heater, dt_heater_k)
        src_w[thermal_sys.heater_src] = p_heater_w
        # the DC thermal map gives every observer temperature from all source powers.
        t_obs_k = t_amb_k + gain_b @ src_w
        t_ring_k = t_obs_k[ring_obs]
        t_heater_k = t_obs_k[heater_obs]
    return (
        p_abs_w,
        p_heater_w,
        t_ring_k,
        t_heater_k,
    )


# the value of ring n in world b of a per-world, per-ring or scalar parameter, as a (1,) array.
# axes - B = worlds, N = rings.
def _helper_heater_parameter_row(
    a: np.ndarray,  # a = value (parameter units) - per-world, per-ring or scalar heater parameter - type float ndarray, shape (B, N), (N,) or (1,)
    b: int,  # b = b (1) - world index - type int scalar
    n: int,  # n = n (1) - ring index - type int scalar
) -> (
    NDArray[np.float64]  # return = value (parameter units) - the parameter of ring n in world b - type float64 ndarray, shape (1,)
):
    a = np.asarray(a, float)
    # a two-dimensional parameter selects world b first.
    a = a[min(b, a.shape[0] - 1)] if a.ndim == 2 else a
    # a single value is shared by every ring.
    return np.ascontiguousarray(a[n:n + 1] if a.size > 1 else a.reshape(1))


# return power in W, voltage in V, and current in A before supply droop.
# use the static heater driver law with DAC errors and resistance at t_heater_k.
# the thermal state already includes heating, so pass zero extra self-heating gain.
def _physics_heater_drive(
    heater_params: HeaterDriverParams,  # heater_params = device (mixed units) - realized heater actuator path of every world - type HeaterDriverParams
    b: int,  # b = b (1) - world index - type int scalar
    n: int,  # n = n (1) - ring index - type int scalar
    code: float,  # code = c (codes) - heater DAC code, truncated to an integer - type float scalar
    t_heater_k: float,  # t_heater_k = T_heater (K) - solved heater-resistor temperature - type float scalar
) -> tuple[
    float,  # return[0] = P_H (W) - delivered heater power before supply droop - type float scalar
    float,  # return[1] = V (V) - delivered actuator voltage before supply droop - type float scalar
    float,  # return[2] = I_H (A) - heater current before supply droop - type float scalar
]:
    from mrm.plant import electrical
    # a per-world parameter with one row is shared by every world.
    law = int(heater_params.law[b if heater_params.law.shape[0] > 1 else 0])
    # a parameter with fewer world or ring rows than requested reuses its last row.
    bit_errors = heater_params.bit_err_lsb[min(b, heater_params.bit_err_lsb.shape[0] - 1)]
    bows = heater_params.inl_bow_lsb[min(b, heater_params.inl_bow_lsb.shape[0] - 1)]
    # use the static heater driver law with DAC errors.
    drive = np.array([electrical.physics_normalized_dac_drive(
        int(code), heater_params.bits, bit_errors[min(n, len(bit_errors) - 1)], bows[min(n, len(bows) - 1)],
    )])
    power_w = np.zeros(1)
    voltage_v = np.zeros(1)
    current_a = np.zeros(1)
    resistance_ohm = np.zeros(1)
    flags = np.zeros(1, np.int8)
    # the thermal state already includes heating, so pass zero extra self-heating gain.
    electrical.solver_heater_power_row(drive, law, np.array([t_heater_k]), np.zeros(1),
                                       _helper_heater_parameter_row(heater_params.r_cold_ohm, b, n),
                                       _helper_heater_parameter_row(heater_params.tcr_per_k, b, n),
                                       _helper_heater_parameter_row(heater_params.tcr_ref_k, b, n),
                                       _helper_heater_parameter_row(heater_params.v_full_scale_v, b, n),
                                       _helper_heater_parameter_row(heater_params.i_full_scale_a, b, n),
                                       _helper_heater_parameter_row(heater_params.p_full_scale_w, b, n),
                                       _helper_heater_parameter_row(heater_params.compliance_v, b, n), power_w,
                                       voltage_v, current_a, resistance_ohm, flags)
    return (
        float(power_w[0]),
        float(voltage_v[0]),
        float(current_a[0]),
    )


# static heater power of one code at the solved heater temperature.
def _physics_heater_power_at_code(
    heater_params: HeaterDriverParams,  # heater_params = device (mixed units) - realized heater actuator path of every world - type HeaterDriverParams
    b: int,  # b = b (1) - world index - type int scalar
    n: int,  # n = n (1) - ring index - type int scalar
    code: int,  # code = c (codes) - heater DAC code - type int scalar
    t_heater_k: float,  # t_heater_k = T_heater (K) - solved heater-resistor temperature - type float scalar
) -> (
    float  # return = P_H (W) - delivered heater power before supply droop - type float scalar
):
    # the bisection needs only the power element of the drive result.
    return _physics_heater_drive(heater_params, b, n, code, t_heater_k)[0]


# find the smallest code reaching p_w at the solved heater temperature.
# bisect the monotone static code-to-power map, including resistance temperature dependence.
# return NaN when maximum code cannot reach the requested power.
def _solver_heater_code_for_power(
    heater_params: HeaterDriverParams,  # heater_params = device (mixed units) - realized heater actuator path of every world - type HeaterDriverParams
    b: int,  # b = b (1) - world index - type int scalar
    n: int,  # n = n (1) - ring index - type int scalar
    p_w: float,  # p_w = P_H (W) - requested heater power - type float scalar
    t_heater_k: float,  # t_heater_k = T_heater (K) - solved heater-resistor temperature - type float scalar
) -> (
    float  # return = c (codes) - smallest register code whose static heater power reaches p_w, or NaN when code_max cannot reach it - type float scalar
):
    low_code, high_code = int(heater_params.code_lo), int(heater_params.code_hi)
    # return NaN when maximum code cannot reach the requested power.
    if _physics_heater_power_at_code(heater_params, b, n, high_code, t_heater_k) < p_w:
        return math.nan
    # the lowest register code already reaches the requested power.
    if _physics_heater_power_at_code(heater_params, b, n, low_code, t_heater_k) >= p_w:
        return float(low_code)
    # bisect the monotone static code-to-power map until adjacent codes bracket p_w.
    while high_code - low_code > 1:
        # test the midpoint code to halve the bracket.
        mid_code =(low_code + high_code) // 2
        # keep high_code as a code that reaches p_w.
        if _physics_heater_power_at_code(heater_params, b, n, mid_code, t_heater_k) >= p_w:
            high_code = mid_code
        else:
            # low_code stays a code that falls short of p_w.
            low_code = mid_code
    return float(high_code)
