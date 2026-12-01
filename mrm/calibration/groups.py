"""Find the calibration problem for a measurement. Bench and bank protocols live under protocols/."""

from mrm.calibration.protocols.inputs import (
    BANK,
    BENCH,
    Context,
    LEAF_ALPHA_OTHER,
    LEAF_CAPACITANCE_0V,
    LEAF_COUPLER_DISPERSION,
    LEAF_DLN_ALPHA_DT_HEATER,
    LEAF_DLN_ALPHA_DT_RING,
    LEAF_DRIVE_SWING,
    LEAF_HEATER_FULL_SCALE,
    LEAF_HEATER_SELF_RATIO,
    LEAF_JUNCTION_EFF,
    LEAF_LINE_OFFSET,
    LEAF_MONITOR_GAIN,
    LEAF_P_FSR,
    LEAF_Q_LOADED,
    LEAF_RESONANCE_OFFSET,
    LEAF_R_COLD,
    LEAF_SERIES_RESISTANCE,
    io_write_range_preset,
)

from mrm.calibration.protocols.coupling import (
    BRANCH_START_ALPHA_OTHER_DB_PER_CM,
    BRANCH_WALL,
    CouplingConstants,
    DB_PER_CM_TO_PER_M,
    ER_MECHANISMS,
    assembly_coupling_er_problems,
    physics_instrument_notch_depth,
)

from mrm.calibration.protocols.heater import (
    CAL4_COMMON_SIGMA_NM,
    HEATER_THERMO,
    assembly_heater_problems,
)

from mrm.calibration.protocols.junction import (
    CAL5_POWERS,
    assembly_eo_problems,
    assembly_junction_problems,
    assembly_offset_problems,
)

from mrm.calibration.protocols.monitor import (
    CAL8_SETPOINTS,
    assembly_monitor_problems,
)

from mrm.calibration.protocols.modulation import (
    CAL14_BIAS_V,
    assembly_modulation_depth_problems,
    validation_modulation_scan,
)

from mrm.calibration.protocols.dac import (
    CAL9_THERMO,
    validation_heater_codes,
    assembly_dac_problems,
)

from mrm.calibration.protocols.laser import (
    assembly_laser_problems,
)

__all__ = [
    "BANK",
    "BENCH",
    "BRANCH_START_ALPHA_OTHER_DB_PER_CM",
    "BRANCH_WALL",
    "CAL14_BIAS_V",
    "CAL4_COMMON_SIGMA_NM",
    "CAL5_POWERS",
    "CAL8_SETPOINTS",
    "CAL9_THERMO",
    "Context",
    "CouplingConstants",
    "DB_PER_CM_TO_PER_M",
    "ER_MECHANISMS",
    "HEATER_THERMO",
    "LEAF_ALPHA_OTHER",
    "LEAF_CAPACITANCE_0V",
    "LEAF_COUPLER_DISPERSION",
    "LEAF_DLN_ALPHA_DT_HEATER",
    "LEAF_DLN_ALPHA_DT_RING",
    "LEAF_DRIVE_SWING",
    "LEAF_HEATER_FULL_SCALE",
    "LEAF_HEATER_SELF_RATIO",
    "LEAF_JUNCTION_EFF",
    "LEAF_LINE_OFFSET",
    "LEAF_MONITOR_GAIN",
    "LEAF_P_FSR",
    "LEAF_Q_LOADED",
    "LEAF_RESONANCE_OFFSET",
    "LEAF_R_COLD",
    "LEAF_SERIES_RESISTANCE",
    "assembly_coupling_er_problems",
    "validation_heater_codes",
    "assembly_dac_problems",
    "assembly_eo_problems",
    "assembly_heater_problems",
    "assembly_junction_problems",
    "assembly_laser_problems",
    "assembly_modulation_depth_problems",
    "validation_modulation_scan",
    "assembly_monitor_problems",
    "physics_instrument_notch_depth",
    "assembly_offset_problems",
    "io_write_range_preset",
]
