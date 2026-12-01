# Build the passive optical parameters of every ring and the input comb of laser lines.
from __future__ import annotations

import numpy as np

from mrm.params import relations
from mrm.params.config import Config
from mrm.params.realization.backscatter import _assembly_backscatter_coefficients
from mrm.params.realization.layout import _assembly_line_metadata
from mrm.params.realization.properties import LaserParams, OpticsParams
from mrm.params.realization.world_inputs import WorldInputs
from mrm.units import C0


# Collect the ring geometry, loss, coupling and temperature derivatives around each cold resonance.
def _assembly_device_optics(
    cfg: Config,  # cfg = device (declared units) - validated preset and simulation settings - type Config
    inputs: WorldInputs,  # inputs = fields (SI units) - solved device quantities and their fallback record - type WorldInputs
    line_wavelengths_m: np.ndarray,  # line_wavelengths_m = wavelength (m) - assigned nominal line, shape (worlds, rings) where worlds counts devices and rings counts resonators - type np.ndarray
    device_seeds: np.ndarray,  # device_seeds = seeds (1) - fabrication seed per device, shape equal to world count - type np.ndarray
    variation_mode: str,  # variation_mode = variation (1) - sample for manufactured devices or off for nominal amplitudes - type str scalar
) -> (
    OpticsParams  # return = optics (SI units) - immutable fields used by the common optical equations - type OpticsParams
):
    B, N = line_wavelengths_m.shape
    BN, B1 = (B, N), (B, 1)
    q_l = inputs.packing_field(relations.P_QL, BN)
    lam_res = inputs.packing_field("derived.optics.lambda_res_cold_m", BN)
    return OpticsParams(
        lambda_line_m=line_wavelengths_m.copy(), lambda_res_cold_m=lam_res,
        resonance_offset_m=inputs.packing_field(relations.P_OFFSET, BN),
        t_ref_k=inputs.packing_field(relations.P_OFFSET_T, B1),
        bias_ref_v=inputs.packing_field("ring.optics.resonance_offset_ref_bias_v", B1, 0.0, "0 V"),
        radius_m=inputs.packing_field(relations.P_RADIUS, BN), length_m=inputs.packing_field("derived.optics.length_m", BN),
        n_eff=inputs.packing_field("derived.optics.n_eff_phase", BN), n_eff_configured=inputs.packing_field(relations.P_NEFF, BN),
        n_g=inputs.packing_field(relations.P_NG, BN),
        dn_g_dlambda_per_m=inputs.packing_field("ring.optics.dn_g_dlambda_per_nm", BN, 0.0),
        order=np.broadcast_to(inputs.values[relations.P_ORDER], BN).astype(np.int64),
        fsr_hz=inputs.packing_field("derived.optics.fsr_hz", BN),
        round_trip_time_s=inputs.packing_field("derived.optics.round_trip_time_s", BN), q_loaded=q_l,
        q_intrinsic=inputs.packing_field(relations.P_QI, BN), q_through=inputs.packing_field(relations.P_QT, BN),
        q_drop=inputs.packing_field(relations.P_QD, BN),
        kappa2_through=inputs.packing_field("derived.optics.kappa2_through", BN),
        kappa2_drop=inputs.packing_field("derived.optics.kappa2_drop", BN),
        round_trip_amplitude=inputs.packing_field("derived.optics.round_trip_amplitude", BN),
        alpha_i_per_m=inputs.packing_field("derived.optics.alpha_i_per_m", BN),
        alpha_heat_per_m=inputs.packing_field("derived.optics.alpha_heat_per_m", BN),
        # The absorbed fraction equals heat-producing loss divided by total intrinsic loss when a complete loss budget supplies it.
        heat_fraction=inputs.packing_field(relations.P_ETA, BN) if relations.P_ETA in inputs.values else (
            inputs.packing_field("derived.optics.alpha_heat_per_m", BN) / inputs.packing_field("derived.optics.alpha_i_per_m", BN)),
        dln_kappa2_through_dlambda_per_m=inputs.packing_field("ring.optics.dln_kappa2_through_dlambda_per_nm", BN,
                                                           0.0),
        dln_kappa2_drop_dlambda_per_m=inputs.packing_field("ring.optics.dln_kappa2_drop_dlambda_per_nm", BN, 0.0),
        dln_alpha_dt_ring_per_k=inputs.packing_field("ring.optics.dln_alpha_dt_ring_per_k", BN, 0.0),
        dln_alpha_dt_heater_per_k=inputs.packing_field("ring.optics.dln_alpha_dt_heater_per_k", BN, 0.0),
        dn_eff_dt_per_k=inputs.packing_field(relations.P_DNDT, BN),
        d2n_eff_dt2_per_k2=inputs.packing_field("derived.optics.d2n_eff_dt2_per_k2", BN),
        alpha_l_per_k=inputs.packing_field(relations.P_ALPHA_L, B1),
        alpha_l_slope_per_k2=inputs.packing_field(relations.P_ALPHA_L_SLOPE, B1, 0.0),
        backscatter_splitting_hz=inputs.packing_field("ring.optics.backscatter_splitting_ghz", BN, 0.0, "zero splitting when unspecified"),
        # Optical frequency divided by loaded Q gives the full resonance linewidth in hertz.
        fwhm_hz=C0 / (lam_res * q_l),
        # A measured intrinsic Q can supply the total loss without resolving free-carrier absorption separately.
        alpha_fca_per_m=inputs.packing_field(relations.P_A_FCA, BN) if relations.P_A_FCA in inputs.values else np.full(BN,
            np.nan),
        backscatter_rb=_assembly_backscatter_coefficients(cfg, inputs.values, device_seeds, variation_mode, B, N),
    )


# Supply the launched line powers, frequencies and shared input path to the laser model.
def _assembly_device_lasers(
    cfg: Config,  # cfg = device (declared units) - validated preset and simulation settings - type Config
    inputs: WorldInputs,  # inputs = fields (SI units) - solved device quantities and their fallback record - type WorldInputs
    B1: tuple[int, int],  # B1 = dimensions (1) - world count followed by one shared die value - type tuple[int, int]
    grid_frequencies_hz: np.ndarray,  # grid_frequencies_hz = grid (Hz) - nominal frequency of each wavelength, shape equal to line count - type np.ndarray
    directions: tuple[str, ...],  # directions = labels (1) - transmit or receive direction for each line in grid order - type tuple[str, ...]
) -> (
    LaserParams  # return = comb (SI units) - laser and input-path parameters for each device and line - type LaserParams
):
    L = len(grid_frequencies_hz)
    BL = (B1[0], L)
    line_power_w = inputs.packing_field("laser.power_per_line_dbm", BL)
    # The grid is common to every world. Add the individual laser’s detuning in hertz.
    actual_frequencies_hz = grid_frequencies_hz[None, :] + inputs.packing_field("laser.line_offset_ghz", BL, 0.0)
    return LaserParams(
        line_freq_hz=actual_frequencies_hz, line_freq_grid_hz=grid_frequencies_hz, power_w=line_power_w,
        # A loss expressed as a natural-log power ratio transmits exp(-loss) of the launched power.
        input_transmission=np.exp(-inputs.packing_field("optical_path.chip_input_loss_db", B1)),
        bus_loss_per_m=inputs.packing_field("optical_path.bus_loss_db_per_mm", B1, 0.0),
        rin_per_hz=inputs.packing_field("laser.rin_db_per_hz", B1, 0.0),
        linewidth_hz=inputs.packing_field("laser.linewidth_mhz", B1, 0.0),
        direction=directions, **_assembly_line_metadata(cfg, L))
