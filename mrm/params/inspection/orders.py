"""Find neighboring resonance orders relative to the other transmitted wavelengths."""
from __future__ import annotations

import math

import numpy as np
from mrm.params.realization.properties import PlantParams
from mrm.units import C0
from mrm.plant.phase import PhaseParams


# find how close each locked ring's other resonances come to other TX lines.
# for world b, put the ring's own order on its assigned line.
# solve other cold resonances with Newton steps on the plant's phase model, then translate them by the lock shift.
# include group-index dispersion and coupling dispersion.
# use the coupled-mode linewidth at each order's wavelength.
# search both directions through `ceil(TX_span / FSR) + 1` neighboring orders.
# return per-ring minimum distances in Hz and linewidths, plus one detail row per ring and order.
# a ring with no other TX line has infinite distance.
# this supports the adjacent-order bound BND-1, which asks for at least two linewidths of separation.
# the validation replica uses the same definition but discards orders beyond the TX span plus two linewidths.
def solver_adjacent_order_distances(
    p: PlantParams,  # p = devices (SI units) - solved optical, thermal, laser and geometric parameters for all worlds - type PlantParams
    b: int = 0,  # b = world (1) - zero-based device row in the parameter batch - type int scalar
) -> tuple[
    np.ndarray,  # return[0] = margin (Hz) - smallest frequency gap for each ring, shape (rings,) where rings counts resonators - type np.ndarray
    np.ndarray,  # return[1] = margin (linewidths) - smallest gap divided by the local linewidth per ring, same shape as the frequency margin - type np.ndarray
    list[dict],  # return[2] = orders (mixed units) - per-ring and per-order frequencies, linewidths, wavelengths and distances - type list[dict]
]:
    from mrm.plant import optics
    from mrm.plant import phase
    # An invalid index would silently read another manufactured device through negative indexing.
    if isinstance(b, (bool, np.bool_)) or not isinstance(b, (int, np.integer)) or not 0 <= b < p.batch:
        raise IndexError(f"world index must be an integer from 0 to {p.batch - 1}")
    phase_params = PhaseParams.packing_ring_phase_parameters(p)
    f_lines = np.asarray(p.laser.line_freq_hz, float)[b]
    n_lines = f_lines.size
    # Older single-direction layouts can omit line directions. Those lines are transmitting channels.
    directions = tuple(p.laser.direction) if len(p.laser.direction) == n_lines else ("tx",) * n_lines
    tx_mask = np.array([d == "tx" for d in directions])
    # The assignment identifies which laser belongs to each ring when excluding its own line.
    ring_to_line = np.asarray(p.layout.ring_to_line, dtype=np.int64)
    n_rings = int(p.n_rings)
    fsr = np.broadcast_to(p.optics.fsr_hz, (p.batch, n_rings))[b]
    # Only transmitting lines set the frequency span that a neighboring order could cross.
    span = float(np.ptp(f_lines[tx_mask])) if np.any(tx_mask) else 0.0
    minimum_hz, minimum_linewidths = np.full(n_rings, np.inf), np.full(n_rings, np.inf)
    rows: list[dict] = []
    # Each ring has its own dispersion, cold resonance and assigned line.
    for n in range(n_rings):
        own_line = int(ring_to_line[n])
        # Exclude the assigned carrier so a ring does not count its own lock as an interfering resonance.
        other_tx_hz = f_lines[tx_mask & (np.arange(n_lines) != own_line)]
        # With no second transmitting line this ring has no neighboring channel to hit.
        if other_tx_hz.size == 0:
            # Its infinite distance is already recorded and it has no candidate orders to report.
            continue
        ring_row = phase_params.ring[b, n]
        cold_resonance_m = float(ring_row[phase.RING_PARAMETER_COLUMN_COLD_RESONANCE_WAVELENGTH])
        own_order = round(float(ring_row[phase.RING_PARAMETER_COLUMN_EFFECTIVE_INDEX] * ring_row[phase.RING_PARAMETER_COLUMN_ROUND_TRIP_LENGTH]) / cold_resonance_m)   # n_eff L = m lambda_res
        shift = C0 / f_lines[own_line] - cold_resonance_m                                # the lock - order m on its line
        max_order_offset = int(math.ceil(span / fsr[n])) + 1
        order_offsets = np.array([k for k in range(-max_order_offset, max_order_offset + 1) if k != 0], dtype=float)
        target_phase_rad = 2.0 * math.pi * (own_order + order_offsets)
        cold_wavelength_m = cold_resonance_m - order_offsets * cold_resonance_m ** 2 * fsr[n] / C0                           # higher order = bluer
        # Refine the initial FSR estimate until the plant phase equals the requested integer order.
        for _ in range(50):
            cold = physics_cold_ring_at_wavelengths(phase_params, b, n, cold_wavelength_m)
            # One Newton correction divides the phase mismatch by its wavelength derivative, using the local round-trip time.
            step = (cold["phi0"] - target_phase_rad) * cold_wavelength_m * cold_wavelength_m / (2.0 * math.pi * C0 * cold["trt"])
            cold_wavelength_m = cold_wavelength_m + step
            # The wavelength correction has converged only when every candidate order has settled.
            if np.max(np.abs(step)) < 1e-19:
                # A correction below 10^-19 m is well below the precision reported for these optical wavelengths.
                break
        else:
            # An unconverged root cannot provide a reliable adjacent-channel margin.
            raise RuntimeError(f"the neighboring resonance solve of ring {n} did not converge")
        # Locking the assigned order translates the model's cold resonance comb by the measured wavelength shift.
        order_wavelength_m = cold_wavelength_m + shift
        cold = physics_cold_ring_at_wavelengths(phase_params, b, n, order_wavelength_m)
        ki, ke, kd = optics.physics_exact_ring_to_coupled_mode_parameters(cold["k2t"], cold["k2d"], cold["a0"], cold["trt"])
        fwhm = (np.asarray(ki) + np.asarray(ke) + np.asarray(kd)) / (2.0 * math.pi)
        # Convert solved order wavelengths to frequency before taking differences with the laser channels.
        order_frequency_hz = C0 / order_wavelength_m
        distance_hz = np.min(np.abs(order_frequency_hz[:, None] - other_tx_hz[None, :]), axis=1)
        minimum_hz[n] = float(distance_hz.min())
        minimum_linewidths[n] = float(np.min(distance_hz / fwhm))
        # Save the individual order that produced each margin so an unexpectedly close line can be investigated.
        for j, k in enumerate(order_offsets):
            # Present wavelength in nm and frequency in THz or GHz alongside the dimensionless ratio to local linewidth.
            rows.append({"ring": n, "order_offset": int(k), "lam_nm": float(order_wavelength_m[j] * 1e9),
                         "f_thz": float(order_frequency_hz[j] / 1e12), "fwhm_ghz": float(fwhm[j] / 1e9),
                         "distance_ghz": float(distance_hz[j] / 1e9), "distance_fwhm": float(distance_hz[j] / fwhm[j])})
    return (
        minimum_hz,
        minimum_linewidths,
        rows,
    )


# evaluate one ring at its reference temperature and bias with the heater off.
# `lam` is a wavelength vector in m.
# return phase in rad, round-trip time in s, the two power-coupling fractions, and round-trip amplitude.
# allocate the extra outputs required by the shared phase kernel, then retain only these values.
def physics_cold_ring_at_wavelengths(
    phase_params: PhaseParams,  # phase_params = optics (mixed SI units) - packed ring coefficients and junction tables for these devices - type PhaseParams
    b: int,  # b = world (1) - zero-based device row in the parameter batch - type int scalar
    n: int,  # n = ring (1) - zero-based resonator within the selected device - type int scalar
    lam: np.ndarray,  # lam = wavelength (m) - probe wavelengths in vacuum, shape (probes,) where probes counts the wavelength samples - type np.ndarray
) -> (
    dict  # return = response (mixed SI units) - phase, round-trip time, intrinsic amplitude and both power couplings versus probe wavelength - type dict
):
    from mrm.plant import phase
    ring_row = np.ascontiguousarray(phase_params.ring[b, n][None, :])
    table_row = phase_params.helper_junction_table_row(b)
    lam = np.ascontiguousarray(lam, dtype=float)
    n_lam = lam.size
    reference_temp_k = np.array([ring_row[0, phase.RING_PARAMETER_COLUMN_REFERENCE_TEMPERATURE]])
    # The cold device is evaluated at its calibrated electrical bias with no extra heater shift.
    reference_bias_v = np.array([ring_row[0, phase.RING_PARAMETER_COLUMN_REFERENCE_REVERSE_BIAS]])
    out = {k: np.zeros((1, n_lam)) for k in ("phi0", "phi1", "a0", "a1", "e0", "e1", "k2t", "k2d", "trt")}
    unused_outputs = [np.zeros((1, 2)) for _ in range(3)]
    phase.physics_evaluate_ring_optical_inputs(ring_row, lam, reference_temp_k, reference_temp_k.copy(), reference_bias_v,
        reference_bias_v.copy(), phase_params.grid, phase_params.dneff[table_row],
                          phase_params.alpha_fca[table_row], phase_params.capacitance[table_row],
                          phase_params.r_series[table_row], out["phi0"], out["phi1"], out["a0"], out["a1"],
                          out["e0"], out["e1"], out["k2t"], out["k2d"], out["trt"], *unused_outputs,
                          np.zeros(1, np.int8))
    return {k: out[k][0] for k in ("phi0", "trt", "k2t", "k2d", "a0")}
