# Read the endpoint of a NumPy reference tick and scan for the best stable modulation.
from __future__ import annotations

import math

import numpy as np

from mrm.plant import optics, phase
from mrm.plant.electrical import HeaterTickOut, BiasTickOut
from mrm.sim.kernel_ref import ReferenceEngine
from mrm.units import C0


# solve the cold wavelength in m for a specified round-trip phase order.
# Newton steps solve `n(x)*L/x = target` using the exact phase-model derivative.
# use five fixed iterations and retain the same floating-point operation order as the compiled kernel so the comparison can be bit for bit.
def solver_cold_wavelength(
    rp_row: np.ndarray,  # rp_row = rp (mixed units) - coefficients for one ring in the phase parameter table - type np.ndarray, shape (phase coefficients,)
    x0: float,  # x0 = x0 (m) - initial cold wavelength for Newton iteration - type float
    target: float,  # target = m_target (1) - desired round-trip phase in cycles - type float
) -> float:  # return = lambda_cold (m) - cold resonance wavelength at the requested phase order - type float scalar
    reference_wavelength_m = float(rp_row[phase.RING_PARAMETER_COLUMN_COLD_RESONANCE_WAVELENGTH])
    effective_index = float(rp_row[phase.RING_PARAMETER_COLUMN_EFFECTIVE_INDEX])
    group_index = float(rp_row[phase.RING_PARAMETER_COLUMN_GROUP_INDEX])
    d_group_index_d_wavelength_per_m = float(rp_row[phase.RING_PARAMETER_COLUMN_GROUP_INDEX_WAVELENGTH_DERIVATIVE])
    length_m = float(rp_row[phase.RING_PARAMETER_COLUMN_ROUND_TRIP_LENGTH])
    cold_wavelength_m = float(x0)
    # Use the compiled solver's five Newton corrections so both paths can compare the same longitudinal order.
    for _ in range(5):
        # The fitted phase dispersion is a local expansion about the cold reference wavelength.
        wavelength_offset_m = cold_wavelength_m - reference_wavelength_m
        effective_index_at_wavelength = (
            effective_index
            + (effective_index - group_index) * wavelength_offset_m / reference_wavelength_m
            - 0.5
            * d_group_index_d_wavelength_per_m
            * wavelength_offset_m
            * wavelength_offset_m
            / reference_wavelength_m
        )
        # The group index is n minus wavelength times dn/dwavelength for this same expansion.
        group_index_at_wavelength = (
            group_index
            + d_group_index_d_wavelength_per_m * wavelength_offset_m
            + 0.5
            * d_group_index_d_wavelength_per_m
            * wavelength_offset_m
            * wavelength_offset_m
            / reference_wavelength_m
        )
        # The number of cycles around the ring is n_eff times length divided by wavelength.
        phase_order_residual = effective_index_at_wavelength * length_m / cold_wavelength_m - target
        # Its slope is minus group index times length divided by wavelength squared, which sets the Newton correction.
        cold_wavelength_m = (
            cold_wavelength_m
            + phase_order_residual
            * cold_wavelength_m
            * cold_wavelength_m
            / (group_index_at_wavelength * length_m)
        )
    return cold_wavelength_m


# compute endpoint Truth independently from the compiled Truth routine.
# derive detuning of the order nearest each declared line.
# count wrong-line state using the assignment rule.
# combine optical outputs, temperatures, photocurrent, and BER into per-ring arrays.
# tick identifies the interval start.
def packing_reference_truth(
    engine: ReferenceEngine,  # engine = reference (mixed units) - current NumPy device state and packed ring parameters - type ReferenceEngine
    k: int,  # k = k (ticks) - start tick of the interval whose endpoint is recorded - type int
    out_rl: np.ndarray,  # out_rl = P_ring_line (mixed units) - packed optical outputs by world, channel, ring and line - type np.ndarray, shape (worlds, output rows, rings, lines)
    out_r: np.ndarray,  # out_r = P_ring (mixed units) - packed ring outputs by world, channel and ring - type np.ndarray, shape (worlds, output rows, rings)
    out_l: np.ndarray,  # out_l = P_line (mixed units) - packed laser-line outputs by world, channel and line - type np.ndarray, shape (worlds, output rows, lines)
    p_chip: np.ndarray,  # p_chip = P_chip (W) - power per laser line entering the chip in each world - type np.ndarray, shape (worlds, lines)
    lam: np.ndarray,  # lam = lambda_line (m) - laser wavelength by world and line at the end of the tick - type np.ndarray, shape (worlds, lines)
    decl: np.ndarray,  # decl = line (1) - line assigned to each ring in each world - type np.ndarray, shape (worlds, rings)
    t_pd: np.ndarray,  # t_pd = T_pd (K) - monitor photodiode temperature by world and ring - type np.ndarray, shape (worlds, rings)
    p_bus: np.ndarray,  # p_bus = P_bus (W) - optical bus power supplied to the monitor model by world and ring - type np.ndarray, shape (worlds, rings)
    hout: HeaterTickOut,  # hout = heater (mixed units) - heater electrical state over this tick - type HeaterTickOut
    bout: BiasTickOut,  # bout = bias (mixed units) - bias driver state over this tick - type BiasTickOut
    oma: np.ndarray,  # oma = OMA (W) - through-port optical modulation amplitude for each world and ring - type np.ndarray, shape (worlds, rings)
    t_base_end: np.ndarray,  # t_base_end = T_base (K) - base temperature in each world at the endpoint - type np.ndarray, shape (worlds,)
) -> dict:  # return = trace (mixed units) - endpoint signals keyed by the trace field names and tick index - type dict
    B, N, L, P = engine.B, engine.N, engine.L, engine.P
    det = np.zeros((B, N))
    order = np.zeros((B, N), np.int64)
    line_on = np.full((B, N), -1, np.int64)
    fwhm_hz = np.asarray(P.fwhm_hz)
    # Each world has its own temperatures, resonances and declared line assignments.
    for b in range(B):
        # v is a view of the optical workspace for this world.
        v = engine._packing_view_self_heating_rows(b)
        phi0r, phi1r, dpl, tref, s0, beta = v.phi0r, v.phi1r, v.dpl, v.tref, v.s0, v.beta
        # The thermal shift integrates the temperature-dependent tuning slope from its reference temperature.
        temperature_rise_k = engine.t_ring[b] - tref
        shift = s0 * (temperature_rise_k + 0.5 * beta * temperature_rise_k * temperature_rise_k)
        # Use the midpoint of the two driven phases to locate the resonance relative to every laser.
        mean_phase = 0.5 * (phi0r + phi1r) + dpl * shift[:, None]
        m = np.floor(mean_phase / (2 * math.pi) + 0.5)
        # Convert the phase left after removing whole turns to a first-order wavelength offset for the capture test.
        d = (mean_phase - 2 * math.pi * m) / dpl  # (N, L), first order (wrong-line window)
        order[b] = m[np.arange(N), decl[b]].astype(np.int64)
        # For the declared line, use the dispersive wavelength solve to record detuning in metres.
        for n in range(N):  # the declared line exactly
            # l is the index of the laser assigned to this ring.
            l = int(decl[b, n])
            # Remove the mean electrical shift and the thermal shift to express the endpoint in cold coordinates.
            x_end = lam[b, l] - (0.5 * (engine.shift[b, n, 0] + engine.shift[b, n, 1]) + shift[n])
            det[b, n] = solver_cold_wavelength(engine.phase.ring[b, n], x_end, float(order[b, n])) - x_end
        # Convert linewidth from Hz to metres at each laser wavelength using the magnitude of d(wavelength)/d(frequency).
        fw = lam[b][None, :] ** 2 * fwhm_hz[b][:, None] / C0
        within_window = np.abs(d) <= float(P.wrong_window) * fw
        dd = np.where(within_window, np.abs(d), np.inf)
        best = np.argmin(dd, axis=1)
        # When no line falls inside the capture window, retain the −1 sentinel for an unassigned ring.
        line_on[b] = np.where(np.isfinite(dd[np.arange(N), best]), best, -1)
    # Assignments can require the declared line, allow a common rotation or leave the mapping unrestricted.
    mode = int(P.assign_mode)
    wrong = np.zeros((B, N), bool)
    # A common rotation of assignments, if permitted, is assessed within one world.
    for b in range(B):
        # Only rings with a captured laser can be counted as being on the wrong line.
        on = line_on[b] >= 0
        # A fixed assignment counts any captured line different from its declaration.
        if mode == 0:
            # A ring outside every capture window has no detected line and is scored separately as unlocked.
            wrong[b] = on & (line_on[b] != decl[b])
        # A rotational assignment allows all captured rings to move by the same number of channels.
        elif mode == 1:
            # Wrapping modulo the line count gives the same offset across the end of the channel grid.
            line_offsets = (line_on[b] - decl[b]) % L
            # At least one captured ring is needed to identify a common rotation.
            if on.any():
                vals, counts = np.unique(line_offsets[on], return_counts=True)
                common = vals[np.argmax(counts)]
                # Only departures from the most common offset count as wrong assignments.
                wrong[b] = on & (line_offsets != common)
    # Relative OMA compares the two through-port powers with the incident power on the same ring and line.
    pin = out_rl[np.arange(B)[:, None], optics.RING_LINE_OUTPUT_ROW_INPUT_POWER, np.arange(N)[None, :], decl]
    t1 = out_rl[
        np.arange(B)[:, None],
        optics.RING_LINE_OUTPUT_ROW_LEVEL_ONE_THROUGH_POWER,
        np.arange(N)[None, :],
        decl,
    ]
    t0 = out_rl[
        np.arange(B)[:, None],
        optics.RING_LINE_OUTPUT_ROW_LEVEL_ZERO_THROUGH_POWER,
        np.arange(N)[None, :],
        decl,
    ]
    # A dark line has zero measurable modulation. The vectorized division also visits zero-power entries.
    with np.errstate(divide="ignore", invalid="ignore"):
        # Divide the absolute difference between the two optical levels by their input power only for an illuminated line.
        rel = np.where(pin > 0, np.abs(t1 - t0) / pin, 0.0)
    declared_wavelength_m = lam[np.arange(B)[:, None], decl]
    # Convert the assigned line’s full frequency linewidth to half a linewidth in metres.
    hw = 0.5 * declared_wavelength_m**2 * fwhm_hz / C0
    monitor_hw = engine.plant.monitor_hw
    i_sig, i_d = monitor_hw.physics_signal_and_dark_currents(
        out_r[:, optics.RING_OUTPUT_ROW_TOTAL_CLOCKWISE_DROP_POWER], p_bus, t_pd
    )
    # The receiver sees the optical modulation after the modeled link loss.
    datapath_hw = engine.plant.datapath_hw
    from scipy.special import erfc

    # Scale the received amplitude to the reference Q at the specified receiver sensitivity.
    q = datapath_hw.q_ref * oma * datapath_hw.link_t[:, None] / datapath_hw.oma_sens_w
    # The Gaussian tail gives the bit error probability. With zero received modulation the bits are indistinguishable.
    ber = np.where(oma * datapath_hw.link_t[:, None] > 0, 0.5 * erfc(q / math.sqrt(2.0)), 0.5)
    # The receiver floor bounds the error probability even at large signal amplitude.
    ber = np.maximum(ber, datapath_hw.ber_floor)
    return {
        "tick": k,
        "t_ring_k": engine.t_ring.copy(),
        "t_heater_k": engine.t_heater.copy(),
        "t_pd_k": t_pd,
        "p_heater_w": hout.p_w.copy(),
        "p_abs_w": out_r[:, optics.RING_OUTPUT_ROW_TOTAL_ABSORBED_POWER].copy(),
        "lam_res_m": declared_wavelength_m + det,
        "detuning_m": det,
        "detuning_hwhm": det / hw,
        "p_drop_w": out_r[:, optics.RING_OUTPUT_ROW_TOTAL_CLOCKWISE_DROP_POWER].copy(),
        "i_monitor_a": i_sig + i_d,
        "p_in_w": pin,
        "oma_w": oma,
        "reloma": rel,
        "heater_code": engine.heater.io_latched_heater_codes.astype(float),
        "bias_v": bout.v_avg.copy(),
        "order": order,
        "line_on": line_on,
        "wrong": wrong,
        "t_base_k": np.repeat(t_base_end[:, None], N, axis=1),
        "ber": ber,
        "declared_line": decl.copy(),
        "p_out_w": out_l[:, optics.LASER_LINE_OUTPUT_ROW_BUS_OUTPUT_POWER].copy(),
        "p_chip_w": p_chip.copy(),
    }

# scan relOMA and apply the same static stability rule as the kernel oracle.
# evaluate both data levels around each declared line.
# retain the stable maximum and unrestricted maximum separately.
# when oracle lock reference is enabled, refine the selected point with its neighboring samples and convert phase to exact resonance detuning.
def physics_reference_oracle(
    engine: ReferenceEngine,  # engine = reference (mixed units) - current NumPy device state and packed ring parameters - type ReferenceEngine
    lam: np.ndarray,  # lam = lambda_line (m) - laser wavelength by world and line at the end of the tick - type np.ndarray, shape (worlds, lines)
    decl: np.ndarray,  # decl = line (1) - line assigned to each ring in each world - type np.ndarray, shape (worlds, rings)
    rho: np.ndarray,  # rho = rho (1) - fraction of one bits for each world and ring - type np.ndarray, shape (worlds, rings)
) -> None:  # return = state (mixed units) - writes stable modulation and the lock reference into the engine - type None
    # B is the number of worlds, N is the rings per world, and P is the packed device parameter record.
    B, N, P = engine.B, engine.N, engine.P
    scan_points = int(engine.plant.S.oracle_phi.shape[1])
    # x is the trial detuning in full linewidths, sampled uniformly from −1.5 to +1.5.
    x = -1.5 + 3.0 * np.arange(scan_points) / (scan_points - 1)
    z_opt = np.asarray(P.z_opt_self)
    ring = optics.physics_evaluate_exact_ring_response
    # The packed optical state contains the ring parameters and endpoint powers of one world.
    for b in range(B):
        # v is a view of the optical workspace for this world.
        v = engine._packing_view_self_heating_rows(b)
        phi0r, phi1r, a0, a1, e0, e1, psi = v.phi0r, v.phi1r, v.a0, v.a1, v.e0, v.e1, v.psi
        k2t, k2d, trt, dpl, tref, s0, beta = v.k2t, v.k2d, v.trt, v.dpl, v.tref, v.s0, v.beta
        out_rl = v.out_rl
        rb = v.rb
        two = engine.packed_i[b, optics.SELF_HEATING_HEADER_INDEX_TWO_DATA_LEVELS_FLAG] != 0
        # Choose the assigned line before calculating the linewidth and the static feedback for this ring.
        for n in range(N):
            # l is the index of the laser assigned to this ring.
            l = int(decl[b, n])
            # Use the local magnitude of wavelength change per hertz to express the full linewidth in metres.
            fwhm = lam[b, l] ** 2 * float(P.fwhm_hz[b, n]) / C0
            # Hold the phase separation between the zero and one data levels fixed as the heater moves their midpoint.
            dphi = phi1r[n, l] - phi0r[n, l]
            # Their average phase determines which longitudinal order the scan should follow.
            mean = 0.5 * (phi0r[n, l] + phi1r[n, l])
            # m is the nearest whole number of phase cycles around the ring.
            m = math.floor(mean / (2 * math.pi) + 0.5)
            # Measure temperature relative to the reference where the tuning slope was specified.
            temperature_rise_k = engine.t_ring[b, n] - tref[n]
            # Thermal impedance (K/W) times the local tuning slope (m/K) gives wavelength feedback in m/W.
            selfheat_gain = z_opt[b, n] * s0[n] * (1.0 + beta[n] * temperature_rise_k)
            # Convert the trial offset in metres to phase and add it to the chosen whole-turn resonance.
            base = 2 * math.pi * m + dpl[n, l] * x * fwhm
            # Evaluate the zero level half a drive phase below the trial midpoint.
            r0 = ring(base - 0.5 * dphi, k2t[n, l], k2d[n, l], a0[n, l], trt[n, l], rb[n], psi[n, l])
            # Evaluate the one level the same distance above the trial midpoint using its own field loss.
            r1 = ring(base + 0.5 * dphi, k2t[n, l], k2d[n, l], a1[n, l], trt[n, l], rb[n], psi[n, l])
            # Only two-level heating uses the bit population to weight the absorbed-power slope.
            one_weight = rho[b, n] if two else 0.0
            # The exact ring responses are through power per incident watt, so their absolute difference is relative OMA.
            reloma = np.abs(r1.physics_through_port_power - r0.physics_through_port_power)
            # The power derivative is input watts times the weighted absorbed fraction per radian times radians per metre, holding laser wavelength fixed.
            d_absorbed_power_d_resonance_wavelength = (
                out_rl[optics.RING_LINE_OUTPUT_ROW_INPUT_POWER, n, l]
                * ((1 - one_weight) * e0[n, l] * r0.dloss_dphi + one_weight * e1[n, l] * r1.dloss_dphi)
                * dpl[n, l]
            )
            # A small extra wavelength shift decays when the static feedback in m/W times W/m is below one.
            stable = selfheat_gain * d_absorbed_power_d_resonance_wavelength < 1.0
            # The unrestricted peak includes points where optical heating would amplify a perturbation.
            engine.oracle_unr[b, n] = reloma.max()
            # If the scan has no stable point, the stable-modulation diagnostic reports zero.
            engine.oracle[b, n] = reloma[stable].max() if stable.any() else 0.0
            # Only an experiment using the modulation optimum as its lock reference needs to store its detuning.
            if engine.lock_ref_oracle:
                # first maximum among the stable points (all points when none is stable), as the kernel's scan, refined by the parabola through it and its neighbours (same side of the stability limit)
                best_index = (
                    int(np.argmax(np.where(stable, reloma, -1.0))) if stable.any() else int(np.argmax(reloma))
                )
                # Multiply the selected coordinate in linewidths by the full linewidth in metres.
                best_detuning_m = x[best_index] * fwhm
                # A three-point refinement needs neighboring samples on both sides within the same admissible region.
                if 0 < best_index < scan_points - 1 and (
                    not stable.any() or (stable[best_index - 1] and stable[best_index + 1])
                ):
                    # The second difference measures the curvature of the parabola through these three OMA samples.
                    curvature = reloma[best_index - 1] - 2.0 * reloma[best_index] + reloma[best_index + 1]
                    # A negative second difference identifies a maximum that can be refined inside the grid cell.
                    if curvature < 0.0:
                        # The parabolic vertex moves the maximum by at most half the spacing between samples.
                        refinement = min(
                            max(0.5 * (reloma[best_index - 1] - reloma[best_index + 1]) / curvature, -0.5),
                            0.5,
                        )
                        # Convert the fractional sample displacement to metres before adding it to the grid estimate.
                        best_detuning_m = best_detuning_m + refinement * 3.0 / (scan_points - 1) * fwhm
                # Remove the mean drive shift and integrated thermal tuning from the current laser wavelength.
                x_now = lam[b, l] - (
                    0.5 * (engine.shift[b, n, 0] + engine.shift[b, n, 1])
                    + s0[n] * (temperature_rise_k + 0.5 * beta[n] * temperature_rise_k * temperature_rise_k)
                )
                # x_m is the cold resonance wavelength in metres for the selected integer order.
                x_m = solver_cold_wavelength(engine.phase.ring[b, n], x_now, float(m))
                # Apply the scan displacement in phase cycles and solve the two cold wavelengths to obtain the reference detuning in metres.
                engine.lock_ref[b, n] = x_m - solver_cold_wavelength(
                    engine.phase.ring[b, n], x_m, m + dpl[n, l] * best_detuning_m / (2 * math.pi)
                )
