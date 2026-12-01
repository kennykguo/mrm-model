# Store realized device properties in SI units, with one row of each array per world.
from __future__ import annotations

from dataclasses import dataclass, field, fields
from typing import Any

import numpy as np


# realize() could not build a consistent PlantParams (timing rules, lag bound, missing artefacts).
class RealizeError(ValueError):
    pass


# make an ndarray contiguous and read-only (other values pass through).
def _freeze(x):
    if isinstance(x, np.ndarray):
        x = np.ascontiguousarray(x)
        x.setflags(write=False)
    return x


# make each array field contiguous and read-only after construction.
class _Frozen:

    def __post_init__(self):
        for field_info in fields(self):
            value = getattr(self, field_info.name)
            if isinstance(value, np.ndarray):
                object.__setattr__(self, field_info.name, _freeze(value))


# cold-cavity optics at the stated reference temperature and bias.
# ring arrays have shape `(B, N)`.
# `n_eff` is phase-consistent after order rounding.
# `n_eff_configured` retains the original effective index.
@dataclass(frozen=True)
class OpticsParams(_Frozen):
    lambda_line_m: np.ndarray          # (B,N) nominal grid wavelength of each ring's assigned line
    lambda_res_cold_m: np.ndarray      # (B,N) cold resonance = lambda_line - resonance_offset
    resonance_offset_m: np.ndarray     # (B,N) blue offset (line - cold resonance)
    t_ref_k: np.ndarray                # (B,1) temperature of lambda_res_cold
    bias_ref_v: np.ndarray             # (B,1) reverse bias of lambda_res_cold
    radius_m: np.ndarray               # (B,N) r_ref of the phase model
    length_m: np.ndarray               # (B,N) 2 pi R
    n_eff: np.ndarray                  # (B,N) phase-consistent n_eff at lambda_res_cold (m lambda_res / L)
    n_eff_configured: np.ndarray       # (B,N) n_eff as configured (solver), before the order rounding
    n_g: np.ndarray                    # (B,N)
    dn_g_dlambda_per_m: np.ndarray     # (B,N) group-index dispersion (0 when absent)
    order: np.ndarray                  # (B,N) int64 longitudinal order m
    fsr_hz: np.ndarray                 # (B,N)
    round_trip_time_s: np.ndarray      # (B,N) n_g L / c
    q_loaded: np.ndarray               # (B,N)
    q_intrinsic: np.ndarray            # (B,N)
    q_through: np.ndarray              # (B,N)
    q_drop: np.ndarray                 # (B,N)
    kappa2_through: np.ndarray         # (B,N) per-pass power coupling at lambda_res_cold
    kappa2_drop: np.ndarray            # (B,N)
    round_trip_amplitude: np.ndarray   # (B,N) a = exp(-alpha_i L / 2)
    alpha_i_per_m: np.ndarray          # (B,N) intrinsic power attenuation
    alpha_heat_per_m: np.ndarray       # (B,N) heat-producing part of alpha_i
    heat_fraction: np.ndarray          # (B,N) eta
    dln_kappa2_through_dlambda_per_m: np.ndarray  # (B,N) (0 when absent)
    dln_kappa2_drop_dlambda_per_m: np.ndarray     # (B,N) (0 when absent)
    dln_alpha_dt_ring_per_k: np.ndarray           # (B,N) (0 when absent)
    dln_alpha_dt_heater_per_k: np.ndarray         # (B,N) (0 when absent)
    dn_eff_dt_per_k: np.ndarray        # (B,N) at T0 (R1)
    d2n_eff_dt2_per_k2: np.ndarray     # (B,N) (R1)
    alpha_l_per_k: np.ndarray          # (B,1) length expansion at T0
    alpha_l_slope_per_k2: np.ndarray   # (B,1) (0 when absent or order 1)
    backscatter_splitting_hz: np.ndarray  # (B,N) mode splitting (0 for an ideal unsplit ring)
    fwhm_hz: np.ndarray                # (B,N) c/(lambda Q_L)
    alpha_fca_per_m: np.ndarray        # (B,N) junction FCA loss at the reference bias (nan without a loss budget)
    backscatter_rb: np.ndarray         # (B,N,M_b) complex128 rb_n = 2 pi beta_n/FSR per order (zeros for an unsplit ring)


# temperature sensitivity, DC thermal gains, and the optional dynamic system.
# R1 and R2 provide the anchors.
# `system` contains the assembled dynamics.
# `inputs` retains the assembly inputs even when no system is assembled.
@dataclass(frozen=True)
class ThermalParams(_Frozen):
    dlambda_dt_s0_m_per_k: np.ndarray  # (B,N) s0 at T0
    dlambda_dt_beta_per_k: np.ndarray  # (B,1) beta (0 when thermo_optic_order = 1)
    dlambda_dt_t0_k: np.ndarray        # (B,1) T0
    t_ring_lock_k: np.ndarray          # (B,N) diagnostic - lock temperature at ambient T_ref
    s_lock_m_per_k: np.ndarray         # (B,N) s(T_lock)
    heater_efficiency_m_per_w: np.ndarray  # (B,N) FSR/P_FSR (R2)
    z_heater_ring_k_per_w: np.ndarray  # (B,N) Z_heater->ring(0) (R2)
    z_ratio_opt_heater: np.ndarray     # (B,1)
    z_opt_ring_k_per_w: np.ndarray     # (B,N) z_ratio * Z_heater->ring
    self_heating_gain_m_per_w: np.ndarray  # (B,N) s(T_lock) * Z_opt->ring  (per absorbed W)
    system: Any = None                 # result of mrm.plant.thermal.assembly_thermal_system, or None
    inputs: Any = None                 # ThermalInputs (always present)


# inputs for thermal assembly, retained even when no assembly hook runs.
# `interim` holds per-world `(B, 1)` values in SI.
# its distance names use m.
# heater and optical DC gains are `(B, N)` arrays in K/W.
# family and stack are enum codes with name tables.
# `scales` holds untargeted thermal uncertainty draws as `(B,)` factors.
# `dt_s` is the plant tick in seconds.
# model and rom_path identify the thermal source in recorded realizations.
# layout sites and ring pitch keep um for the assembly API.
@dataclass(frozen=True)
class ThermalInputs:

    model: str
    rom_path: str | None
    interim: dict
    z_heater_ring_k_per_w: np.ndarray
    z_opt_ring_k_per_w: np.ndarray
    dlambda_dt_s0_m_per_k: np.ndarray
    dlambda_dt_beta_per_k: np.ndarray
    dlambda_dt_t0_k: np.ndarray
    family: np.ndarray
    family_names: tuple
    stack: np.ndarray
    stack_names: tuple
    scales: dict
    dt_s: float
    scaling_hypothesis: tuple = ()
    sites_um: dict = field(default_factory=dict)
    temp_sensors: list = field(default_factory=list)
    ring_pitch_um: float | None = None
    sha256: str | None = None


# reverse-bias junction parameters for the analytic depletion law.
# the analytic wavelength shift is `A*((V + Vbi)**m - Vbi**m)` in m.
# table values describe full-circumference index, absorption, and electrical properties.
# `fill_fraction` selects the active part of the ring.
@dataclass(frozen=True)
class JunctionParams(_Frozen):
    fill_fraction: np.ndarray          # (B,N)
    depletion_a_m: np.ndarray          # (B,N) A of the analytic law, metres (A = eff0 / (m Vbi^(m-1)))
    v_bi_v: np.ndarray                 # (B,1)
    depletion_exponent: np.ndarray     # (B,1) m
    eff_at_0v_m_per_v: np.ndarray      # (B,N) dlambda/dV at 0 V
    dqi_dv_frac_per_v: np.ndarray      # (B,N) (0 when absent)
    capacitance_at_0v_f: np.ndarray    # (B,N) (0 when absent)
    series_resistance_ohm: np.ndarray  # (B,N) (0 when absent)
    loss_ratio_q: np.ndarray           # (B,1) q = lambda d_alpha/(4 pi d_n) (nan when absent)


# heater resistance, driver limits, DAC errors, and readback settings.
# driver codes are 0 for voltage, 1 for current, and 2 for power.
# each world uses its selected law and that law's corresponding full scale.
@dataclass(frozen=True)
class HeaterParams(_Frozen):
    p_fsr_w: np.ndarray                # (B,N)
    r_cold_ohm: np.ndarray             # (B,N) at r_ref_temp_k
    r_ref_temp_k: np.ndarray           # (B,1)
    tcr_per_k: np.ndarray              # (B,1)
    driver_mode: np.ndarray            # (B,1) int64
    full_scale_v: np.ndarray           # (B,1) (nan when not given)
    full_scale_a: np.ndarray           # (B,1)
    full_scale_w: np.ndarray           # (B,1)
    dac_bits: int
    code_min: int
    code_max: int
    slew_codes_per_s: np.ndarray       # (B,1) inf = unlimited
    settle_tau_s: np.ndarray           # (B,1) 0 = no filter
    dac_inl_lsb: np.ndarray            # (B,1)
    dac_dnl_lsb: np.ndarray            # (B,1)
    compliance_v: np.ndarray           # (B,1) inf when absent
    max_update_hz: float               # inf when absent
    readback_present: bool
    supply_power_max_w: float          # array.heater_total_power_max_w (inf when absent)
    supply_current_max_a: float        # array.heater_supply_current_max_a (inf when absent)
    dac_bit_err_z: np.ndarray          # (B,N,dac_bits) standard normals for the per-bit DAC errors (stream variation)
    inl_bow_u: np.ndarray              # (B,N) uniforms in [-1, 1] for the INL bow (stream variation)
    # heater V/I readback (read by mrm.plant.sensing.ReadbackHw.assembly_readback_from_plant)
    readback_adc_bits: int = 0                       # 0 when absent
    readback_v_full_scale_v: np.ndarray | None = None  # (B,1) nan when absent
    readback_i_full_scale_a: np.ndarray | None = None  # (B,1) nan when absent
    readback_noise_rms_codes: np.ndarray | None = None  # (B,1) 0 when absent
    readback_average: bool = False                   # boxcar over the sample period (True) or track-and-hold


# bias actuator tx.bias.
@dataclass(frozen=True)
class BiasDacParams(_Frozen):
    bits: int
    v_min_v: np.ndarray                # (B,1)
    v_max_v: np.ndarray                # (B,1)
    update_period_ticks: int           # 1 when no update rate is given
    slew_v_per_s: np.ndarray           # (B,1) inf when absent
    settle_tau_s: np.ndarray           # (B,1)
    noise_rms_codes: np.ndarray        # (B,1)


# photodiode, analog front end, and ADC parameters for the drop-port monitor.
# include dark-current temperature dependence, background, noise, gain errors, and optional reference tap.
# front-end code 0 is RC and code 1 is integrate-dump.
@dataclass(frozen=True)
class MonitorParams(_Frozen):
    responsivity_a_per_w: np.ndarray   # (B,N)
    gain_scale: np.ndarray             # (B,1) lumped nuisance factor (1 when absent)
    dark_i0_a: np.ndarray              # (B,1)
    dark_t0_k: np.ndarray              # (B,1)
    dark_activation_j: np.ndarray      # (B,1)
    background_fraction: np.ndarray    # (B,N)
    afe_type: int
    afe_tau_s: float
    integration_window_ticks: int
    adc_period_ticks: int
    adc_bits: int
    adc_full_scale_a: np.ndarray       # (B,1)
    adc_offset_codes: np.ndarray       # (B,N)
    adc_gain_error_frac: np.ndarray    # (B,N)
    adc_inl_lsb: np.ndarray            # (B,1)
    adc_dnl_lsb: np.ndarray            # (B,1)
    input_noise_a_per_rt_hz: np.ndarray  # (B,1)
    flicker_corner_hz: np.ndarray      # (B,1)
    adc_ref_tempco_per_k: np.ndarray   # (B,1)
    pga_gains: np.ndarray              # (G,) (empty when absent)
    channels_per_adc: int
    # read by mrm.plant.sensing
    mux_order: str = "round_robin"     # ring.monitor.adc_mux.order
    baseline_a: np.ndarray | None = None  # (B,1) analog baseline subtracted before the ADC (0 when absent)
    stuck_flagged: bool = True         # a stuck converter clears monitor_valid
    flicker_band_min_hz: float = 1e-3  # lowest 1/f pole of the flicker synthesis
    ref_tap_present: bool = False      # reference-tap PD on the bus before the bank
    ref_tap_coupling_frac: np.ndarray | None = None  # (B,1) bus power fraction to the tap (nan when absent)
    ref_tap_responsivity_a_per_w: np.ndarray | None = None  # (B,1) nan = the drop PD's
    ref_tap_dark_i0_a: np.ndarray | None = None  # (B,1) nan = the drop PD's
    adc_ref_site: str = "package_base"  # ring.monitor.adc_ref_site - package_base | monitor_pd


# temperature-sensor placement, sample timing, noise, and calibration errors.
# type codes are 0 for diode, 1 for RTD, and 2 for thermistor.
# site index -1 uses the attachment string instead of a named layout site.
@dataclass(frozen=True)
class TempSensorParams(_Frozen):
    names: tuple
    type: np.ndarray                   # (S,) int64
    site_index: np.ndarray             # (S,) int64 index into LayoutParams.site_names (-1 when attached)
    attach: tuple                      # (S,) attach strings ('' when a site is given)
    sample_period_ticks: np.ndarray    # (S,) int64
    latency_ticks: np.ndarray          # (B,S) int64 (scaled by the latency uncertainty)
    noise_rms_k: np.ndarray            # (B,S)
    flicker_corner_hz: np.ndarray      # (B,S)
    resolution_k: np.ndarray           # (B,S)
    offset_k: np.ndarray               # (B,S) drawn per device from offset_sigma_k
    gain_error_frac: np.ndarray        # (B,S) drawn per device from gain_error_sigma_frac
    self_heating_k: np.ndarray         # (B,S)
    adc_bits: np.ndarray | None = None  # (S,) int64 converter bits (0 when absent)
    code_zero_k: np.ndarray | None = None  # (S,) absolute temperature that code 0 reads (nan when absent)


# data path (bit statistics, error counter, BER) and the data-activity heat inputs — the junction CV^2 heat in the ring (swing, transition density, R_drv) and the driver's own heat (static power, energy per transition).
@dataclass(frozen=True)
class DatapathParams(_Frozen):
    bitrate_hz: np.ndarray             # (B,1) (nan when absent)
    bitstat_window_bits: int           # 0 when absent
    error_count_period_ticks: int      # 0 when absent
    transition_density: np.ndarray     # (B,1) (nan when absent)
    driver_output_resistance_ohm: np.ndarray  # (B,1) (nan when absent)
    driver_static_power_w: np.ndarray  # (B,1) (0 when absent)
    driver_energy_per_transition_j: np.ndarray  # (B,1) (0 when absent)
    swing_pp_v: np.ndarray             # (B,N) (nan when absent)
    level_convention: np.ndarray       # (B,1) int64 - 0 centered, 1 one_sided (driver.level_convention, per world)
    # BER and bit-statistics hardware (nan when absent - then mrm.plant.datapath uses its module constants)
    rx_sensitivity_oma_w: np.ndarray | None = None   # (B,N) receiver OMA sensitivity at ber_ref, W
    ber_ref: np.ndarray | None = None                # (B,1)
    link_transmission: np.ndarray | None = None      # (B,1) exp(-link_loss) TX bus output -> RX PD
    ber_floor: np.ndarray | None = None              # (B,1)
    bitstat_bw_hz: np.ndarray | None = None          # (B,1)
    bitstat_noise_a_per_rt_hz: np.ndarray | None = None  # (B,1)


# laser lines.
# Line k = 0..L-1 in increasing frequency unless a lines table is given.
@dataclass(frozen=True)
class LaserParams(_Frozen):
    line_freq_hz: np.ndarray           # (B,L) actual frequency = grid + static error
    line_freq_grid_hz: np.ndarray      # (L,) nominal grid
    power_w: np.ndarray                # (B,L) at the laser-module output
    input_transmission: np.ndarray     # (B,1) exp(-chip_input_loss) (laser output -> first ring)
    bus_loss_per_m: np.ndarray         # (B,1) attenuation coefficient between rings (0 when absent)
    rin_per_hz: np.ndarray             # (B,1) (0 when absent)
    linewidth_hz: np.ndarray           # (B,1) (0 when absent)
    direction: tuple                   # (L,) 'tx' | 'rx'
    source_laser: tuple = ()           # (L,) laser module of each line ('' when the lines table does not say)
    pol: tuple = ()                    # (L,) 'te' | 'tm'


# named sites on the die.
# Rings are sites ring0..ring{N-1}.
@dataclass(frozen=True)
class LayoutParams(_Frozen):
    site_names: tuple                  # (S_sites,)
    site_xy_m: np.ndarray              # (S_sites, 2)
    site_kind: tuple                   # (S_sites,)
    ring_site_index: np.ndarray        # (N,) int64
    ring_xy_m: np.ndarray              # (N, 2)
    ring_distance_m: np.ndarray        # (N, N)
    bus_order: np.ndarray              # (N,) int64 ring index at each bus position
    ring_to_line: np.ndarray           # (N,) int64 assigned line of each ring
    ring_spacing_on_bus_m: float       # 0 when absent


# timing in whole plant ticks of dt_s (s).
@dataclass(frozen=True)
class TimingParams(_Frozen):
    dt_s: float
    controller_period_ticks: int       # 0 when controller_interface.update_rate_hz is absent
    adc_period_ticks: int
    integration_window_ticks: int      # 0 for an rc front end
    monitor_latency_ticks: np.ndarray  # (B,1) int64
    heater_latency_ticks: np.ndarray   # (B,1) int64
    bias_latency_ticks: np.ndarray     # (B,1) int64
    readback_latency_ticks: np.ndarray  # (B,1) int64 (0 when absent)
    readback_period_ticks: int         # 0 when absent
    error_count_latency_ticks: np.ndarray  # (B,1) int64 (0 when absent)
    latency_scale: np.ndarray          # (B,1) the world's latency scale (1 when no entry)
    # sim.* settings the kernel needs (reset protocol, auto substeps)
    reset_protocol: int = 0            # 0 laser_ramp, 1 branch_low, 2 branch_high (sim.reset_protocol)
    reset_ramp_ticks: int = 0          # laser turn-on ramp of laser_ramp (sim.reset_ramp_s - 0 when absent)
    substep_policy: int = 0            # 0 fixed, 1 auto (sim.substep_policy)
    max_detuning_step_m: float = 0.2e-12   # sim.max_detuning_step_pm (schema default 0.2 pm)
    min_samples_per_dither_period: int = 8  # sim.min_samples_per_dither_period (schema default 8)


# model switches in the fixed integer order consumed by the compiled kernel.
@dataclass(frozen=True)
class FidelityFlags(_Frozen):
    self_heating: int        # 1 on, 0 off
    thermo_optic_order: int  # 1 or 2
    thermal_model: int       # 0 interim, 1 rom
    junction_model: int      # reserved packed flag - zero for the analytic junction
    backscatter: int         # 0 off, 1 on
    shot_noise: int          # 1 on, 0 off
    pattern_noise: int       # index in the schema enum (0 off)
    data_modulation: int     # 0 mean, 1 lut
    heater_anchor: int       # 0 lock_slope, 1 fsr_integral

    ORDER = ("self_heating", "thermo_optic_order", "thermal_model", "junction_model", "backscatter",
             "shot_noise", "pattern_noise", "data_modulation", "heater_anchor")

    # int32 array in the order of `FidelityFlags.ORDER`.
    def as_array(self) -> np.ndarray:
        return np.array([getattr(self, n) for n in self.ORDER], dtype=np.int32)


# all parameter groups for a batch of simulated worlds and devices.
# `world` records each shared draw as a `(B,)` array.
# hypotheses use integer indices into `world_choices`.
# `values` maps paths to SI values for inspection.
# `derivations` records equations and inputs.
# `diagnostics` records residuals, clipping, defaults, and lag gain.
# metadata dictionaries remain ordinary mappings.
@dataclass(frozen=True)
class PlantParams:

    batch: int
    n_rings: int
    n_lines: int
    optics: OpticsParams
    thermal: ThermalParams
    junction: JunctionParams
    heater: HeaterParams
    bias_dac: BiasDacParams
    monitor: MonitorParams
    temp_sensors: TempSensorParams
    datapath: DatapathParams
    laser: LaserParams
    layout: LayoutParams
    timing: TimingParams
    flags: FidelityFlags
    world: dict
    world_choices: dict
    seeds: dict
    config_hash: str
    values: dict = field(repr=False)
    derivations: dict = field(repr=False)
    diagnostics: dict = field(repr=False)
    thermal_inputs: ThermalInputs | None = field(default=None, repr=False)
    derivations_by_world: tuple[dict, ...] = field(default=(), repr=False)

    # return one batch element with its leading batch dimension kept at one.
    # slice group arrays, nested thermal objects, world draws, seeds, values, and per-world diagnostics.
    # retain shared layout and index arrays.
    # support negative indices in the same range as Python indexing.
    def select(self, b: int) -> "PlantParams":
        import dataclasses
        B = self.batch
        if not -B <= b < B:
            raise IndexError(f"batch element {b} out of range for B = {B}")
        b = b % B

        def cut(x, min_ndim=2):
            # group arrays have a batch axis plus a value axis.
            # draws, seeds, and scales can be (B,).
            if isinstance(x, np.ndarray) and x.ndim >= min_ndim and x.shape[0] == B:
                return _freeze(x[b:b + 1].copy())
            return x

        def cut_group(g, nested=False):
            if g is None or isinstance(g, type) or not dataclasses.is_dataclass(g):
                return g
            selected_fields = {}
            for field_info in fields(g):
                value = getattr(g, field_info.name)
                if dataclasses.is_dataclass(value) and not isinstance(value, type):
                    selected_fields[field_info.name] = cut_group(value, nested=True)
                elif nested and isinstance(value, np.ndarray) and value.ndim == 1 and value.dtype.kind == "f":
                    # nested float vectors can be per world.
                    # retain the shared integer index vectors.
                    selected_fields[field_info.name] = cut(value, 1)
                else:
                    selected_fields[field_info.name] = cut(value)
            if isinstance(g, ThermalInputs):
                selected_fields["scales"] = {k: cut(np.asarray(x), 1) for k, x in g.scales.items()}
                selected_fields["interim"] = {k: cut(np.asarray(x)) for k, x in g.interim.items()}
                if len(g.scaling_hypothesis) == B:
                    selected_fields["scaling_hypothesis"] = (g.scaling_hypothesis[b],)
            return dataclasses.replace(g, **selected_fields)

        selected_fields = {}
        for field_info in fields(self):
            value = getattr(self, field_info.name)
            if field_info.name == "layout":
                selected_fields[field_info.name] = value          # not batched
            elif dataclasses.is_dataclass(value) and not isinstance(value, type):
                selected_fields[field_info.name] = cut_group(value)
            elif field_info.name in ("world", "seeds"):
                selected_fields[field_info.name] = {k: cut(x, 1) for k, x in value.items()}
            elif field_info.name == "values":
                selected_fields[field_info.name] = {k: cut(x) for k, x in value.items()}
            elif field_info.name == "diagnostics":
                diagnostics = dict(value)
                if "relation_notes_by_world" in diagnostics:
                    diagnostics["relation_notes"] = diagnostics.pop("relation_notes_by_world")[b]
                if "rom_dc_scale" in diagnostics:
                    diagnostics["rom_dc_scale"] = cut(np.asarray(diagnostics["rom_dc_scale"]), 1)
                if "geometry_draws_nm" in diagnostics:
                    diagnostics["geometry_draws_nm"] = {k: cut(x) for k, x in diagnostics["geometry_draws_nm"].items()}
                if "geometry_dlambda_res_nm" in diagnostics:
                    diagnostics["geometry_dlambda_res_nm"] = cut(np.asarray(diagnostics["geometry_dlambda_res_nm"]))
                selected_fields[field_info.name] = diagnostics
            else:
                selected_fields[field_info.name] = value
        if self.derivations_by_world:
            selected_fields["derivations"] = self.derivations_by_world[b]
            selected_fields["derivations_by_world"] = ()
        selected_fields["batch"] = 1
        return PlantParams(**selected_fields)
