# Pack the bias supply and the high-speed electrical data path used by the live run.
from __future__ import annotations

import numpy as np

from mrm.params.config import Config
from mrm.params.realization.device_timing import _helper_period_ticks
from mrm.params.realization.properties import BiasDacParams, DatapathParams, RealizeError
from mrm.params.realization.world_inputs import WorldInputs


# Set voltage limits, timing and noise for the slow junction-bias supply.
def _assembly_bias_supply(
    cfg: Config,  # cfg = device (declared units) - validated preset and simulation settings - type Config
    inputs: WorldInputs,  # inputs = fields (SI units) - solved device quantities and their fallback record - type WorldInputs
    B1: tuple[int, int],  # B1 = dimensions (1) - world count followed by one shared die value - type tuple[int, int]
) -> (
    BiasDacParams  # return = bias (SI units) - realized DAC settings and voltage limits - type BiasDacParams
):
    bias = BiasDacParams(
        bits=int(cfg.helper_device_value("ring.bias_dac.bits")), v_min_v=inputs.packing_field("ring.bias_dac.v_min_v", B1),
        v_max_v=inputs.packing_field("ring.bias_dac.v_max_v", B1),
        update_period_ticks=_helper_period_ticks(cfg, "ring.bias_dac.update_rate_hz", default=1),
        slew_v_per_s=inputs.packing_field("ring.bias_dac.slew_v_per_s", B1, np.inf, "inf (unlimited)"),
        settle_tau_s=inputs.packing_field("ring.bias_dac.settle_tau_s", B1, 0.0, "0 (no filter)"),
        noise_rms_codes=inputs.packing_field("ring.bias_dac.noise_rms_codes", B1, 0.0))
    # A DAC needs a positive voltage span to map integer codes to output voltage.
    if np.any(bias.v_max_v <= bias.v_min_v):
        raise RealizeError("ring.bias_dac: v_max_v must exceed v_min_v")
    return bias


# Set the fast driver and receiver parameters that turn optical levels into a data-quality estimate.
def _assembly_data_path(
    cfg: Config,  # cfg = device (declared units) - validated preset and simulation settings - type Config
    inputs: WorldInputs,  # inputs = fields (SI units) - solved device quantities and their fallback record - type WorldInputs
    switches: dict[str, np.ndarray],  # switches = choices (1) - enum codes per device, shape (worlds, 1) where worlds counts devices - type dict[str, np.ndarray]
    BN: tuple[int, int],  # BN = dimensions (1) - world count followed by ring count - type tuple[int, int]
    B1: tuple[int, int],  # B1 = dimensions (1) - world count followed by one shared die value - type tuple[int, int]
) -> (
    DatapathParams  # return = data (SI units) - electrical drive, receiver loss, sensitivity, and bit-statistics inputs - type DatapathParams
):
    datapath_default = "nan (mrm.plant.datapath default)"
    return DatapathParams(
        bitrate_hz=inputs.packing_field("datapath.bitrate_gbps", B1, np.nan, "nan (absent)"),
        bitstat_window_bits=int(cfg.helper_device_value("datapath.bitstat_window_bits") or 0),
        error_count_period_ticks=_helper_period_ticks(cfg, "datapath.error_count_period_s", default=0, rate=False),
        transition_density=inputs.packing_field("datapath.transition_density", B1, np.nan, "nan (absent)"),
        driver_output_resistance_ohm=inputs.packing_field("driver.output_resistance_ohm", B1, np.nan, "nan (absent)"),
        driver_static_power_w=inputs.packing_field("driver.static_power_mw", B1, 0.0),
        driver_energy_per_transition_j=inputs.packing_field("driver.energy_per_transition_fj", B1, 0.0),
        swing_pp_v=inputs.packing_field("driver.swing_pp_v", BN, np.nan, "nan (absent)"),
        level_convention=switches["driver.level_convention"].copy(),
        rx_sensitivity_oma_w=inputs.packing_field("datapath.rx_sensitivity_oma_dbm", BN, np.nan, datapath_default),
        ber_ref=inputs.packing_field("datapath.ber_ref", B1, np.nan, datapath_default),
        # The device field stores logarithmic power loss. Exponentiating its negative gives the received power fraction.
        link_transmission=np.exp(-inputs.packing_field("datapath.link_loss_db", B1, np.nan, datapath_default)),
        ber_floor=inputs.packing_field("datapath.ber_floor", B1, np.nan, datapath_default),
        bitstat_bw_hz=inputs.packing_field("datapath.bitstat_bw_ghz", B1, np.nan, datapath_default),
        bitstat_noise_a_per_rt_hz=inputs.packing_field("datapath.bitstat_noise_pa_per_rt_hz", B1, np.nan,
                                                   "nan (the monitor TIA density)"))
