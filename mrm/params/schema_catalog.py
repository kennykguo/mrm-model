# Look up supported preset inputs here by their dotted key. Each entry describes what an experiment can supply.
# The schema registry uses these declarations to check a resolved device before drawing any worlds.
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

# a fidelity condition - ((path, allowed values), ...) - it holds when every path has one of its allowed values
Condition = tuple[tuple[str, tuple[Any, ...]], ...]


# describe a config path's type, scope, provenance requirements, and conditional rules.
# type selects float/int/bool/str/enum, typed lists, table, or map.
# physical marks hardware/world claims.
# level maps realized arrays to global, die (B, 1), ring (B, N), or line (B, L).
# ring/line leaves can use a scalar or a list.
# enum lists allowed words and defines their code order.
# required is unconditional.
# required_if/forbidden_if use conditions where every path must match.
# derived_only prevents presets from specifying a value computed by a relation.
# relation names its R1–R5 groups for documentation and explain.
# per_world allows uncertainty hypotheses to select enum values per world.
# tick marks a period or rate that must align with plant ticks.
# fields describes table record keys.
# table_kind selects list or map layout.
# table provenance belongs to its enclosing leaf.
# default is for settings only, never a physical number.
# bounds are loose sanity checks in config units, chosen to catch unit slips.
# they are not measured physical ranges.
# each leaf's range holds that information.
# doc describes the key for generated views.
@dataclass(frozen=True)
class Key:
    path: str
    type: str = "float"
    doc: str = ""
    level: str = "global"
    physical: bool = True
    required: bool = False
    required_if: Condition = ()
    forbidden_if: Condition = ()
    derived_only: bool = False
    relation: tuple[str, ...] = ()
    enum: tuple[Any, ...] = ()
    default: Any = None
    bounds: tuple[float, float] | None = None
    per_world: bool = False
    tick: str | None = None
    fields: tuple["Key", ...] = ()
    table_kind: str = ""

    # Give a table column its local name even if its declaration carries a full path.
    @property
    def helper_field_name(
        self: Key,  # self = field (1) - declaration of a device input or record column - type Key
    ) -> (
        str  # return = name (1) - final component of the dotted field path - type str
    ):
        return self.path.rsplit(".", 1)[-1]


# Build a condition for a single setting or for several settings that must hold together.
def assembly_condition(
    *pairs: Any,  # pairs = requirements (1) - one path followed by values, or pairs of paths and allowed values - type Any
) -> (
    Condition  # return = condition (1) - immutable paths and the choices accepted at each one - type Condition
):
    # A leading path is shorthand for a single switch with one or several allowed values.
    if len(pairs) >= 2 and isinstance(pairs[0], str):
        return ((pairs[0], tuple(pairs[1:])),)
    return tuple((path, tuple(values)) for path, values in pairs)


# Declare a physical device quantity whose preset value needs a source.
def assembly_physical_field(
    path: str,  # path = field (1) - dotted preset name or table column - type str
    type: str = "float",  # type = representation (1) - schema type accepted for this quantity - type str
    doc: str = "",  # doc = meaning (1) - description printed for an experiment author - type str
    level: str = "die",  # level = scope (1) - whether values apply per device, ring, line or globally - type str
    **options: Any,  # options = rules (1) - bounds, requirements, table columns and other schema attributes - type Any
) -> (
    Key  # return = field (1) - sourced quantity declaration consumed by the parameter loader - type Key
):
    # Recording the physical flag makes the strict loader require provenance for a preset value.
    return Key(path=path, type=type, doc=doc, level=level, physical=True, **options)


# Declare a setting or categorical switch with a value supplied directly by a preset.
def assembly_setting(
    path: str,  # path = field (1) - dotted preset name or table column - type str
    type: str = "str",  # type = representation (1) - schema type accepted for this setting - type str
    doc: str = "",  # doc = meaning (1) - description printed for an experiment author - type str
    **options: Any,  # options = rules (1) - defaults, enum choices and other schema attributes - type Any
) -> (
    Key  # return = field (1) - setting declaration consumed by the parameter loader - type Key
):
    # A setting may have a schema default and does not require a physical evidence record.
    return Key(path=path, type=type, doc=doc, level="global", physical=False, **options)


# The voltage law and conversion per unit junction length both divide by these inputs.
JUNCTION_POSITIVE_INPUTS = ("ring.junction.v_bi_v", "ring.junction.fill_fraction")

# top level, aliases, deleted

# top-level sections of the physical and settings tree
TOP_SECTIONS = ("meta", "fidelity", "sim", "channel_plan", "laser", "optical_path", "ring", "driver", "temp_sensors",
                "layout", "array", "uncertainty", "variation", "controller_interface", "controller", "scenario",
                "metrics", "experiment", "datapath")
# top-level keys that are not sections of the physical tree
SPECIAL_TOP = ("extends", "alts", "relations")
# subtrees that other registries validate - controller and scenario parameters, sweep grids, and the experiment
# records, corners, self reference and acceptance criteria (mrm.sim.experiment). tests/closure/test_presets.py
# checks meta.inventory against archive/docs/research/00_prior_notes_checklist.md.
OPEN_PREFIXES = ("meta.sources", "meta.inventory", "controller.params", "scenario.params", "scenario.aggressor",
                 "scenario.target", "scenario.external_reflection", "experiment.grid", "experiment.controllers",
                 "experiment.record", "experiment.corners", "experiment.self_reference", "experiment.acceptance",
                 "relations")
# ENUM_ALIASES maps each config path to its old and new enum words.
# the loader replaces old words before validation, so saved experiments and run directories still load.
ENUM_ALIASES = {
    "experiment.kind": {"quasi_static": "locked_steady_state"},   # renamed 2026-10-21 (docs/reference/CHANGELOG.md)
}
# keys that were deleted or renamed - a file that still uses one gets this message instead of a did-you-mean
DELETED = {
    "ring.optics.tcmt_orders": "the exact optical field calculation uses the physical backscatter table",
    "ring.thermal.rom_file": "FEM artefacts are evaluated by the offline thermal validation tools",
    "ring.optics.absorbed_fraction": "deleted: the heat fraction now comes from ring.optics.loss_budget",
    "ring.optics.d2n_eff_dt2_per_k2": "deleted: relation R1 derives d2n_eff/dT2 from s(T) = s0*(1 + beta*(T - T0)); "
                                      "set ring.thermal.dlambda_dt_beta_per_k",
    "controller_interface.sensor_latency_samples": "deleted: each latency is stated once, in seconds, by its I/O path",
    "controller_interface.actuator_latency_samples": "deleted: each latency is stated once, in seconds, by its I/O "
                                                     "path",
    "array.pitch_um": "deleted: use layout.ring_pitch_um or layout.sites",
    "temp_sensor": "renamed: use temp_sensors (a table)",
    "ring.thermal.time_scale": "moved: uncertainty.thermal.time_scale_fast / time_scale_slow",
    "variation.time_scale_rel_sigma": "deleted: the thermal time scale is die-level and epistemic, not a per-ring "
                                      "variation",
    "variation.dlambda_dt_rel_sigma": "deleted: dlambda/dT is die-level and epistemic, not a per-ring variation",
    "ring.heater.heater_efficiency_nm_per_mw": "deleted: relation R2 derives the efficiency as "
                                               "ring.heater.efficiency_nm_per_mw",
    "ring.optics.coupling_dispersion_per_nm": "replaced by dln_kappa2_through_dlambda_per_nm and "
                                              "dln_kappa2_drop_dlambda_per_nm",
    "ring.optics.dlnqi_dt_per_k": "split into dln_alpha_dt_ring_per_k and dln_alpha_dt_heater_per_k",
    "ring.monitor.dark_doubling_k": "renamed: ring.monitor.dark_activation_ev (Arrhenius law)",
    "ring.heater.full_scale": "split into full_scale_v, full_scale_a and full_scale_w",
    "ring.optics.tpa_beta_m_per_w": "removed: nonlinear optics is excluded with a computed bound",
    "ring.optics.n2_m2_per_w": "removed: nonlinear optics is excluded with a computed bound",
    "ring.optics.mode_area_um2": "removed: nonlinear optics is excluded with a computed bound",
}

# shared conditions, records


_SITE_FIELDS = (
    assembly_physical_field("x_um", doc="site x position", level="global"),
    assembly_physical_field("y_um", doc="site y position", level="global"),
    assembly_setting("kind", "enum", "site kind",
      enum=("ring", "heater", "aggressor", "monitor_pd", "temp_sensor", "driver", "other")),
    assembly_setting("note", "str", "free text: why the site is there (not read by the model)"),
)
_LINE_FIELDS = (
    assembly_physical_field("freq_thz", doc="line optical frequency", level="global"),
    assembly_setting("direction", "enum", "tx or rx comb", enum=("tx", "rx"), default="tx"),
    assembly_setting("source_laser", "str", "laser module that emits the line"),
    assembly_setting("pol", "enum", "polarization", enum=("te", "tm"), default="te"),
)
_SENSOR_FIELDS = (
    assembly_setting("name", "str", "sensor name (channel temp.<name>)"),
    assembly_setting("site", "str", "layout site name (or use attach)"),
    assembly_setting("attach", "str", "ring_<i> | bank | die (when no site is given)"),
    assembly_setting("type", "enum", "sensor type", enum=("diode", "rtd", "thermistor")),
    assembly_physical_field("sample_rate_hz", doc="conversion rate", level="global", tick="rate"),
    assembly_physical_field("latency_s", doc="conversion latency", level="global", tick="period"),
    assembly_physical_field("noise_rms_k", doc="white noise per sample", level="global"),
    assembly_physical_field("flicker_corner_hz", doc="1/f corner", level="global"),
    assembly_physical_field("resolution_k", doc="quantization step", level="global"),
    assembly_physical_field("offset_sigma_k", doc="uncalibrated offset sigma (drawn per device)", level="global"),
    assembly_physical_field("gain_error_sigma_frac", doc="gain error sigma (drawn per device)", level="global"),
    assembly_physical_field("self_heating_k", doc="sensor self-heating", level="global"),
    assembly_physical_field("adc_bits", "int", "sensor converter bits", level="global"),
    assembly_physical_field("code_zero_c", doc="temperature that code 0 reads (absolute)", level="global"),
)

# key list

PRESET_FIELDS: list[Key] = [
    # meta
    assembly_setting("meta.name", "str", "preset name"),
    assembly_setting("meta.kind", "enum", "preset: strict (no bare physical numbers); experiment: bare physical numbers become "
      "overrides; corner: an extends: file that only selects alternatives; private: NDA data (provenance private); "
      "test: unit-test preset", enum=("preset", "experiment", "corner", "private", "test"), default="preset"),
    assembly_setting("meta.description", "str", "free text"),
    assembly_setting("meta.sources", "map", "extra source keys declared by this file {key: citation} (private and test presets)"),
    assembly_setting("meta.generation_mix", "str", "free text: which hardware generation each block comes from"),
    assembly_setting("meta.inventory", "map", "completeness inventory of archive/docs/research/00_prior_notes_checklist.md: {section: "
      "{item: {status: key | excluded | unknown, keys: [...], reason: ...}}} (validated by "
      "tests/closure/test_presets.py)"),

    # fidelity
    # Single-value entries also validate previously saved runs that record the model explicitly.
    assembly_setting("fidelity.self_heating", "enum", "absorbed light heats its ring during the implicit thermal step",
      enum=("on",), default="on"),
    assembly_setting("fidelity.thermo_optic_order", "enum", "integrate the measured temperature-dependent resonance slope",
      enum=(2,), default=2),
    assembly_setting("fidelity.thermal_model", "enum", "thermal response tied to the measured heater and crosstalk anchors",
      enum=("interim",), default="interim"),
    assembly_setting("fidelity.junction_model", "enum", "analytic depletion junction", enum=("analytic",), default="analytic"),
    assembly_setting("fidelity.optics_model", "enum", "exact two-direction add-drop ring", enum=("exact",), default="exact"),
    assembly_setting("fidelity.backscatter", "enum", "use the ring's physical mode splitting in the field equation",
      enum=("on",), default="on"),
    assembly_setting("fidelity.shot_noise", "enum", "photodiode shot noise from the collected current", enum=("on",), default="on"),
    assembly_setting("fidelity.pattern_noise", "enum", "transmitted traffic pattern during one plant tick",
      enum=("off", "binomial", "prbs7", "prbs9", "prbs15", "prbs23", "prbs31"), default="off"),
    assembly_setting("fidelity.data_modulation", "enum", "weight the optical responses of both data levels by mark density",
      enum=("mean",), default="mean"),
    assembly_setting("fidelity.nonlinear_optics", "enum", "TPA/FCA/Kerr excluded by the model's power bound",
      enum=("off",), default="off"),
    assembly_setting("fidelity.heater_anchor", "enum", "infer thermal resistance over the full measured free spectral range",
      enum=("fsr_integral",), default="fsr_integral"),

    # sim
    assembly_setting("sim.dt_plant_s", "float", "plant tick; every hardware period and latency is a whole number of ticks",
      required=True, bounds=(1e-8, 1e-4)),
    assembly_setting("sim.substep_policy", "enum", "update heat, optical fields and measurements on every plant tick",
      enum=("fixed",), default="fixed"),
    assembly_setting("sim.min_samples_per_dither_period", "int", "historical dither sampling target saved with the timing inputs; it has no effect on a fixed-tick experiment", default=8),
    assembly_setting("sim.max_detuning_step_pm", "float", "detuning limit for the historical variable-step integrator; normal experiments advance every tick", default=0.2),
    assembly_setting("sim.reset_protocol", "enum", "start-up history of Plant.assembly_reset_trajectory(): laser_ramp (the lasers turn on over "
      "sim.reset_ramp_s with every heater at code_min), branch_low (lasers on at once, cold branch) or branch_high "
      "(lasers on at once, hot self-locked branch)", enum=("laser_ramp", "branch_low", "branch_high"),
      default="laser_ramp"),
    assembly_setting("sim.reset_ramp_s", "float", "laser turn-on ramp of laser_ramp (>= 10 tau_slow)"),

    # channel plan
    assembly_physical_field("channel_plan.center_thz", doc="centre of the per-direction grid", level="global", bounds=(150.0, 300.0)),
    assembly_physical_field("channel_plan.spacing_ghz", doc="line spacing seen by one ring bank", level="global", bounds=(10.0, 5000.0)),
    assembly_physical_field("channel_plan.n_lines", "int", "lines per bank", level="global", bounds=(1, 64)),
    assembly_physical_field("channel_plan.lines", "table", "explicit line table (overrides centre/spacing)", level="global",
      fields=_LINE_FIELDS, table_kind="list"),
    assembly_physical_field("channel_plan.ring_to_line", "list_int", "assigned line of each ring (default: identity)", level="global"),

    # laser
    assembly_physical_field("laser.power_per_line_dbm", doc="power per line at the laser-module output", level="line",
      required=True, bounds=(-30.0, 30.0)),
    assembly_physical_field("laser.line_offset_ghz", doc="static frequency error of each line from the grid", level="line",
      bounds=(-500.0, 500.0)),
    assembly_physical_field("laser.rin_db_per_hz", doc="relative intensity noise", level="die", bounds=(-200.0, -100.0)),
    assembly_physical_field("laser.linewidth_mhz", doc="laser linewidth", level="die"),
    assembly_setting("laser.tune.present", "bool", "optional laser.tune actuator", default=False),
    assembly_physical_field("laser.tune.bits", "int", "laser tuning DAC bits", required_if=assembly_condition("laser.tune.present", True),
      bounds=(1, 32)),
    assembly_physical_field("laser.tune.lsb_hz", doc="laser tuning step per code", required_if=assembly_condition("laser.tune.present", True),
      bounds=(0.0, 1e12)),

    # optical path
    assembly_physical_field("optical_path.chip_input_loss_db", doc="laser output to the first ring (fibre, coupler, splitters)",
      required=True, bounds=(0.0, 30.0)),
    assembly_physical_field("optical_path.bus_loss_db_per_mm", doc="bus waveguide loss between rings", bounds=(0.0, 20.0)),
    assembly_physical_field("optical_path.ring_spacing_on_bus_um", doc="bus length between adjacent rings", bounds=(0.0, 1e5)),

    # ring.geometry
    assembly_physical_field("ring.geometry.radius_um", doc="ring radius = the phase reference radius r_ref of n_eff_bent; R3",
      level="ring", relation=("R3_geometry",), bounds=(1.0, 100.0)),
    assembly_physical_field("ring.geometry.width_nm", doc="rib/strip width (informational; sets the artefact)", bounds=(100.0, 2000.0)),
    assembly_physical_field("ring.geometry.film_nm", doc="silicon film thickness (the cross-section hypotheses use 160 or 200)",
      bounds=(50.0, 500.0)),
    assembly_physical_field("ring.geometry.slab_nm", doc="rib slab thickness (0 for a strip)", bounds=(0.0, 300.0)),
    assembly_setting("ring.geometry.xsec", "str", "cross-section hypothesis name (rib160, rib200, strip400x200, ...)"),
    assembly_physical_field("ring.geometry.jacobian", "table", "geometry Jacobian {d: [input names], of: {output: [one coefficient per "
      "input]}}: how each output moves per nm of each geometry error", level="global", table_kind="map"),
    assembly_physical_field("ring.geometry.jacobian_coupling", "table", "second Jacobian block (coupling artefact)", level="global",
      table_kind="map"),

    # ring.optics
    assembly_physical_field("ring.optics.resonance_offset_nm", doc="cold-cavity blue offset: assigned line minus resonance, at the "
      "reference temperature and bias, heater off, P_in -> 0; R3", level="ring", required=True,
      relation=("R3_geometry",), bounds=(-50.0, 50.0)),
    assembly_physical_field("ring.optics.resonance_offset_ref_temp_c", doc="temperature at which resonance_offset_nm is defined",
      required=True, bounds=(-50.0, 150.0)),
    assembly_physical_field("ring.optics.resonance_offset_ref_bias_v", doc="reverse bias at which resonance_offset_nm is defined",
      bounds=(-1.0, 5.0)),
    assembly_physical_field("ring.optics.n_eff", doc="effective index of the bent mode at the resonance, T_ref; R3",
      level="ring", required=True, relation=("R1_thermo_optic", "R3_geometry"), bounds=(1.0, 4.0)),
    assembly_physical_field("ring.optics.n_g", doc="group index of the bent mode; R1, R3", level="ring", relation=("R1_thermo_optic",
      "R3_geometry", "R2_heater_efficiency", "R4_q"), bounds=(1.5, 6.0)),
    assembly_physical_field("ring.optics.dn_g_dlambda_per_nm", doc="group-index dispersion", level="ring", bounds=(-0.1, 0.1)),
    assembly_physical_field("ring.optics.fsr_nm", doc="FSR in wavelength at the assigned line wavelength, i.e. at the locked resonance "
      "(optional R3 member; FSR_lambda = lambda_line^2 FSR/c)",
      level="ring", relation=("R3_geometry",), bounds=(1.0, 50.0)),
    assembly_physical_field("ring.optics.fsr_thz", doc="FSR in frequency (optional R3 member; the FSR hypothesis windows of "
      "uncertainty.fsr are in THz)",
      level="ring", relation=("R3_geometry",), bounds=(0.1, 10.0)),
    assembly_physical_field("ring.optics.order", "int", "longitudinal order m = round(n_eff*L/lambda_res) (R3)", level="ring",
      derived_only=True, relation=("R3_geometry",)),
    assembly_physical_field("ring.optics.q_loaded", doc="loaded Q at reference conditions; R4", level="ring", relation=("R4_q",),
      bounds=(100.0, 1e6)),
    assembly_physical_field("ring.optics.q_intrinsic", doc="intrinsic Q; R4 (derived from the loss budget when it is given)",
      level="ring", relation=("R4_q", "R4_loss_budget"), bounds=(100.0, 1e7)),
    assembly_physical_field("ring.optics.q_through", doc="through-coupler Q; R4", level="ring", relation=("R4_q",), bounds=(100.0, 1e8)),
    assembly_physical_field("ring.optics.q_drop", doc="drop-coupler Q; R4", level="ring", relation=("R4_q",), bounds=(100.0, 1e9)),
    assembly_physical_field("ring.optics.kappa_d_over_kappa", doc="drop decay rate over total decay rate (sets q_drop = q_loaded/x)",
      level="ring", relation=("R4_q",), bounds=(0.0, 0.5)),
    assembly_physical_field("ring.optics.dln_kappa2_through_dlambda_per_nm", doc="through-coupler dispersion d ln K^2/d lambda, "
      "evaluated at each line", level="ring", bounds=(-1.0, 1.0)),
    assembly_physical_field("ring.optics.dln_kappa2_drop_dlambda_per_nm", doc="drop-coupler dispersion", level="ring",
      bounds=(-1.0, 1.0)),
    assembly_physical_field("ring.optics.dln_alpha_dt_ring_per_k", doc="loss change with the mode-weighted ring temperature",
      level="ring", bounds=(-0.1, 0.1)),
    assembly_physical_field("ring.optics.dln_alpha_dt_heater_per_k", doc="loss change with the ROM heater temperature",
      level="ring", bounds=(-0.1, 0.1)),
    assembly_physical_field("ring.optics.loss_budget.alpha_fca_db_per_cm", doc="free-carrier absorption of the junction at the reference "
      "bias", level="ring", relation=("R4_loss_budget",), bounds=(0.0, 1000.0)),
    assembly_physical_field("ring.optics.loss_budget.alpha_other_abs_db_per_cm", doc="other heat-producing absorption (heater doping, "
      "silicide, metal, surface states)", level="ring", relation=("R4_loss_budget",), bounds=(0.0, 1000.0)),
    assembly_physical_field("ring.optics.loss_budget.alpha_scatter_db_per_cm", doc="sidewall scattering (no heat)", level="ring",
      relation=("R4_loss_budget",), bounds=(0.0, 1000.0)),
    assembly_physical_field("ring.optics.loss_budget.alpha_bend_radiation_db_per_cm", doc="bend and slab radiation (no heat)",
      level="ring", relation=("R4_loss_budget",), bounds=(0.0, 1000.0)),
    assembly_physical_field("ring.optics.heat_fraction", doc="eta = heat-producing loss / intrinsic loss (derived from the budget, or "
      "given with q_intrinsic when no component is given)", level="ring", relation=("R4_loss_budget",),
      bounds=(0.0, 1.0)),
    assembly_physical_field("ring.optics.index_weight_oxide", doc="dn_eff/dn_SiO2 of the bent mode (solver; used only by the "
      "implied_index_weight diagnostic)", level="ring", bounds=(0.0, 2.0)),
    assembly_physical_field("ring.optics.dn_eff_dt_per_k", doc="thermo-optic coefficient of the bent mode at T0 (R1); never set it",
      level="ring", derived_only=True, relation=("R1_thermo_optic",)),
    assembly_physical_field("ring.optics.alpha_l_per_k", doc="ring length expansion at T0, substrate-clamped",
      bounds=(0.0, 1e-4)),
    assembly_physical_field("ring.optics.alpha_l_slope_per_k2", doc="d alpha_L / dT", bounds=(-1e-7, 1e-7), required=True),
    assembly_physical_field("ring.optics.backscatter_splitting_ghz", doc="CW/CCW mode splitting 2|beta|/2pi (not the coupling rate)",
      level="ring", bounds=(0.0, 100.0)),
    assembly_setting("ring.optics.backscatter_orders", "int", "M_b: number of independent complex beta values, one per longitudinal "
      "order, repeated periodically over the orders (use 5 or more)", default=5, bounds=(1, 64)),

    # ring.thermal
    assembly_physical_field("ring.thermal.dlambda_dt_pm_per_k", doc="s0 = dlambda/dT at the ring temperature T0: the single thermo-optic "
      "anchor (R1)", level="ring", required=True, relation=("R1_thermo_optic", "R2_heater_z"),
      bounds=(10.0, 200.0)),
    assembly_physical_field("ring.thermal.dlambda_dt_ref_ring_temp_c", doc="T0 of s0", required=True, relation=("R1_thermo_optic",),
      bounds=(-50.0, 250.0)),
    assembly_physical_field("ring.thermal.dlambda_dt_beta_per_k", doc="beta of s(T) = s0*(1+beta*(T-T0))", required=True,
      relation=("R1_thermo_optic",), bounds=(-0.01, 0.01)),
    assembly_physical_field("ring.thermal.z_heater_ring_k_per_mw", doc="Z_heater->ring(0) (R2)", level="ring", derived_only=True,
      relation=("R2_heater_z",)),
    assembly_physical_field("ring.thermal.t_ring_lock_c", doc="ring temperature at lock when the ambient is the offset reference "
      "temperature (diagnostic)", level="ring", derived_only=True),
    assembly_physical_field("ring.thermal.z_ratio_opt_heater", doc="Z_opt->ring(0)/Z_heater->ring(0) (>= 1 for an external heater, by "
      "reciprocity)", required=True, bounds=(0.1, 10.0)),
    assembly_physical_field("ring.thermal.reference_rise_frac", doc="fraction of the ring's mode-weighted temperature rise registered by "
      "the thermometer behind Lightmatter's printed degC values (hypothesis H86_sensor: 0.77-0.86; 1 = the ring "
      "itself). Not used by the plant; replicas and degC scenario targets read it from PlantParams.values",
      bounds=(0.1, 1.0)),
    assembly_setting("ring.thermal.family", "enum", "heater family hypothesis",
      enum=("inring_noundercut", "silicide_undercut", "metal_above"), default="inring_noundercut", per_world=True),
    assembly_setting("ring.thermal.stack", "enum", "die-stack hypothesis", enum=("side_by_side", "stacked_eic"),
      default="side_by_side", per_world=True),
    assembly_physical_field("ring.thermal.tau_fast_s", doc="interim model, heater-to-own-ring path: fast pole", required=True,
      bounds=(1e-8, 1e-2)),
    assembly_physical_field("ring.thermal.share_fast_frac", doc="interim model, heater-to-own-ring path: DC share of the fast pole",
      required=True, bounds=(0.0, 1.0)),
    assembly_physical_field("ring.thermal.tau_slow_s", doc="interim model, heater-to-own-ring path: slow pole", required=True,
      bounds=(1e-8, 1.0)),
    assembly_physical_field("ring.thermal.tail_tau_s", doc="interim model, heater-to-own-ring path: die/package tail pole",
      required=True, bounds=(1e-6, 10.0)),
    assembly_physical_field("ring.thermal.tail_share_frac", doc="interim model, heater-to-own-ring path: DC share of the tail (slow share "
      "= 1 - fast - tail)", required=True, bounds=(0.0, 1.0)),
    assembly_physical_field("ring.thermal.selfheat_tau_s", doc="sub-us waveguide-core pole of the optical self-heating path",
      required=True, bounds=(1e-9, 1e-4)),
    assembly_physical_field("ring.thermal.selfheat_share_frac", doc="DC share of Z_opt in the sub-us pole (rest follows the heater "
      "poles); absent: (z - 1)/z, the largest passive share (mrm.plant.thermal.InterimRom)",
      bounds=(0.0, 1.0)),
    assembly_physical_field("ring.thermal.heater_self_ratio", doc="R_th,H / Z_heater->ring(0): heater resistor observing its own heater",
      bounds=(1.0, 10.0)),
    assembly_physical_field("ring.thermal.heater_node_tau_s", doc="extra pole of the heater-resistor observer",
      bounds=(1e-9, 1e-3)),
    assembly_physical_field("ring.thermal.xt_next_frac", doc="interim crosstalk to the second rank of neighbours",
      bounds=(0.0, 0.5)),
    assembly_physical_field("ring.thermal.site_ref_um", doc="interim site coupling: equals xt_nearest_frac at this distance",
      bounds=(1.0, 1e4)),
    assembly_physical_field("ring.thermal.site_max_frac", doc="interim site coupling cap", bounds=(0.0, 1.0)),
    assembly_physical_field("ring.thermal.site_floor_frac", doc="interim site coupling floor at long range (die sensors, far sites), "
      "fraction of the self DC: the package term; absent: xt_floor_frac",
      bounds=(0.0, 0.5)),
    assembly_physical_field("ring.thermal.pd_offset_um", "list_float", "monitor PD offset from the ring centre (x, y)", level="global"),
    assembly_physical_field("ring.thermal.temp_sensor_offset_um", "list_float", "ring-attached sensor offset (x, y)", level="global"),
    assembly_physical_field("ring.thermal.driver_offset_um", "list_float", "driver offset from the ring centre (x, y)", level="global"),
    assembly_setting("ring.thermal.xt_tau_law", "enum", "monotone time constant with distance and a far-field cap",
      enum=("capped",), default="capped"),
    assembly_setting("ring.thermal.crosstalk_dynamics", "enum", "first-order response anchored to imec crosstalk data",
      enum=("imec",), default="imec"),
    assembly_setting("ring.thermal.scaling_hypothesis", "enum", "how tau scales with the residue",
      enum=("resistance", "capacitance", "independent"), default="resistance", per_world=True),
    assembly_physical_field("ring.thermal.xt_nearest_frac", doc="interim crosstalk to the nearest neighbour, fraction of the self DC",
      required=True, bounds=(0.0, 0.5)),
    assembly_physical_field("ring.thermal.xt_floor_frac", doc="interim crosstalk floor to every other ring", required=True,
      bounds=(0.0, 0.5)),
    assembly_physical_field("ring.thermal.xt_tau_ref_s", doc="tau_xt = max(xt_tau_min_s, xt_tau_ref_s*(d/xt_dist_ref_um)^2), d the "
      "heat-source-to-victim distance (centre distance less the ring radii)",
      required=True, bounds=(1e-6, 1.0)),
    assembly_physical_field("ring.thermal.xt_dist_ref_um", doc="reference heat-source-to-victim distance of xt_tau_ref_s (imec: 60 um at "
      "a 100 um pitch)", required=True,
      bounds=(1.0, 1e4)),
    assembly_physical_field("ring.thermal.xt_tau_min_s", doc="floor of the crosstalk time constant", required=True,
      bounds=(1e-7, 1.0)),
    assembly_physical_field("ring.thermal.xt_tau_far_s", doc="crosstalk time constant beyond xt_far_um (absent: the printed X2 table, see "
      "mrm.plant.thermal.physics_crosstalk_time_constant_s)", bounds=(1e-6, 1.0)),
    assembly_physical_field("ring.thermal.xt_far_um", doc="distance beyond which xt_tau_far_s applies",
      bounds=(1.0, 1e5)),
    assembly_physical_field("ring.thermal.transport_delay_s", doc="optional per-pair transport delay", bounds=(0.0, 1e-3)),

    # ring.heater
    assembly_physical_field("ring.heater.p_fsr_mw", doc="heater power per FSR: the heater anchor (R2)", level="ring",
      required=True, relation=("R2_heater_efficiency",), bounds=(1.0, 200.0)),
    assembly_physical_field("ring.heater.p_fsr_ref_temp_c", doc="stage temperature of the P_FSR measurement (fsr_integral form)",
      bounds=(-50.0, 150.0), required=True),
    assembly_physical_field("ring.heater.p_fsr_ref_wavelength_nm", doc="wavelength of the line the P_FSR measurement was made on: R2 takes "
      "FSR_lambda there, so the efficiency and Z_heater->ring are the same on every line (absent: each ring's line)",
      relation=("R2_heater_efficiency", "R2_heater_z"), bounds=(500.0, 3000.0)),
    assembly_physical_field("ring.heater.efficiency_nm_per_mw", doc="FSR/P_FSR (R2; derived)", level="ring", derived_only=True,
      relation=("R2_heater_efficiency", "R2_heater_z")),
    assembly_physical_field("ring.heater.r_cold_ohm", doc="heater resistance at r_ref_temp_c", level="ring", required=True,
      bounds=(1.0, 1e6)),
    assembly_physical_field("ring.heater.r_ref_temp_c", doc="temperature of r_cold_ohm", required=True, bounds=(-50.0, 150.0)),
    assembly_physical_field("ring.heater.tcr_per_k", doc="R = R0*(1 + tcr*(T_heater - T_ref))", required=True,
      bounds=(-0.01, 0.01)),
    assembly_setting("ring.heater.driver_mode", "enum", "heater driver law hypothesis: the quantity the DAC code sets",
      enum=("voltage", "current", "power"), default="voltage", per_world=True),
    assembly_physical_field("ring.heater.full_scale_v", doc="DAC full scale in voltage drive",
      required_if=assembly_condition("ring.heater.driver_mode", "voltage"), bounds=(0.0, 50.0)),
    assembly_physical_field("ring.heater.full_scale_a", doc="DAC full scale in current drive",
      required_if=assembly_condition("ring.heater.driver_mode", "current"), bounds=(0.0, 1.0)),
    assembly_physical_field("ring.heater.full_scale_w", doc="DAC full scale in power drive",
      required_if=assembly_condition("ring.heater.driver_mode", "power"), bounds=(0.0, 1.0)),
    assembly_physical_field("ring.heater.dac_bits", "int", "heater DAC resolution", required=True, bounds=(1, 32)),
    assembly_physical_field("ring.heater.code_min", "int", "lowest code (a hardware limit, not the measured demand)", bounds=(0, 2**32)),
    assembly_physical_field("ring.heater.code_max", "int", "highest code", bounds=(0, 2**32)),
    assembly_physical_field("ring.heater.slew_codes_per_s", doc="hardware slew limit (absent: unlimited)", bounds=(0.0, 1e15)),
    assembly_physical_field("ring.heater.settle_tau_s", doc="analog settle filter", bounds=(0.0, 1e-2)),
    assembly_physical_field("ring.heater.latency_s", doc="DAC latency (the only place this delay is stated)", required=True, tick="period",
      bounds=(0.0, 1e-2)),
    assembly_physical_field("ring.heater.dac_inl_lsb", doc="DAC INL", bounds=(0.0, 1e4)),
    assembly_physical_field("ring.heater.dac_dnl_lsb", doc="DAC DNL", bounds=(0.0, 1e4)),
    assembly_physical_field("ring.heater.dac_max_update_hz", doc="max DAC update rate", bounds=(0.0, 1e10)),
    assembly_physical_field("ring.heater.driver_compliance_v", doc="current-drive headroom", bounds=(0.0, 100.0)),
    assembly_setting("ring.heater.readback.present", "bool", "heater V/I readback", default=False),
    assembly_physical_field("ring.heater.readback.adc_bits", "int", "readback ADC bits", bounds=(1, 32),
      required_if=assembly_condition("ring.heater.readback.present", True)),
    assembly_physical_field("ring.heater.readback.v_full_scale_v", doc="readback voltage full scale", bounds=(0.0, 100.0)),
    assembly_physical_field("ring.heater.readback.i_full_scale_a", doc="readback current full scale", bounds=(0.0, 10.0)),
    assembly_physical_field("ring.heater.readback.rate_hz", doc="readback rate", tick="rate", bounds=(0.0, 1e9)),
    assembly_physical_field("ring.heater.readback.latency_s", doc="readback latency", tick="period", bounds=(0.0, 1.0)),
    assembly_physical_field("ring.heater.readback.noise_rms_codes", doc="readback ADC noise per sample (absent -> 0)", bounds=(0.0, 1e6)),
    assembly_setting("ring.heater.readback.average", "bool", "readback ADC averages V and I over its sample period (boxcar) instead "
      "of a track-and-hold of the last tick (mrm.plant.sensing.ReadbackHw)", default=False),

    # ring.junction
    assembly_physical_field("ring.junction.fill_fraction", doc="fraction of the circumference occupied by the PN junction", level="ring",
      required=True, bounds=(0.0, 1.0)),
    assembly_physical_field("ring.junction.eff_at_0v_pm_per_v", doc="dlambda/dV at 0 V for the analytic law",
      level="ring", required=True, bounds=(0.0, 1000.0)),
    assembly_physical_field("ring.junction.v_bi_v", doc="built-in voltage", required=True, bounds=(0.0, 2.0)),
    assembly_physical_field("ring.junction.depletion_exponent", doc="m of dlambda = A*((V+Vbi)^m - Vbi^m). Charge control (dlambda ~ "
      "removed charge) gives 1/2 for an abrupt junction and 2/3 for a linearly graded one (docs/research/"
      "03_MRM_COMPACT_MODELS.md, 'Efficiency against bias: the charge-control form'). An earlier design note used "
      "1/3..1/2, the depletion-width exponents. The bounds [1/3, 2/3] cover both: the span "
      "mrm.plant.electrical.assembly_analytic_junction_table accepts",
      required=True, bounds=(1.0 / 3.0, 2.0 / 3.0)),
    assembly_physical_field("ring.junction.dqi_dv_frac_per_v", doc="relative Q_i change per volt", level="ring",
      bounds=(-1.0, 1.0)),
    assembly_physical_field("ring.junction.loss_ratio_q", doc="q = lambda*d_alpha/(4 pi d_n) of the plasma effect",
      bounds=(0.0, 1.0)),
    assembly_physical_field("ring.junction.capacitance_at_0v_ff", doc="junction capacitance", level="ring", bounds=(0.0, 1000.0)),
    assembly_physical_field("ring.junction.series_resistance_ohm", doc="junction series resistance", level="ring", bounds=(0.0, 1e4)),

    # ring.monitor
    assembly_physical_field("ring.monitor.responsivity_a_per_w", doc="drop PD responsivity", level="ring", required=True,
      bounds=(0.0, 2.0)),
    assembly_physical_field("ring.monitor.gain_scale", doc="lumped monitor-gain nuisance factor", bounds=(0.01, 100.0)),
    assembly_physical_field("ring.monitor.dark_i0_na", doc="dark current at dark_t0_c", bounds=(0.0, 1e4)),
    assembly_physical_field("ring.monitor.dark_t0_c", doc="reference temperature of dark_i0_na", bounds=(-50.0, 150.0)),
    assembly_physical_field("ring.monitor.dark_activation_ev", doc="Arrhenius activation energy of the dark current", bounds=(0.0, 2.0)),
    assembly_physical_field("ring.monitor.background_fraction", doc="stray light at the PD, as a fraction of the total bus power at the "
      "ring (all lines, not one line; i += gain_scale R f P_bus)", level="ring", bounds=(0.0, 1.0)),
    assembly_setting("ring.monitor.afe_type", "enum", "monitor analog front end: rc (first-order filter) or integrate_dump (boxcar "
      "integrator, dumped at each ADC sample)", enum=("rc", "integrate_dump"), default="integrate_dump"),
    assembly_physical_field("ring.monitor.integration_window_s", doc="integrate-and-dump boxcar length", tick="period",
      required_if=assembly_condition("ring.monitor.afe_type", "integrate_dump"), bounds=(0.0, 1.0)),
    assembly_physical_field("ring.monitor.afe_tau_s", doc="RC front-end time constant", required_if=assembly_condition("ring.monitor.afe_type", "rc"),
      bounds=(0.0, 1.0)),
    assembly_physical_field("ring.monitor.adc_rate_hz", doc="monitor ADC sample rate", required=True, tick="rate", bounds=(1.0, 1e9)),
    assembly_physical_field("ring.monitor.adc_latency_s", doc="conversion latency (the only place this delay is stated)", required=True,
      tick="period", bounds=(0.0, 1.0)),
    assembly_physical_field("ring.monitor.adc_bits", "int", "monitor ADC bits", required=True, bounds=(1, 32)),
    assembly_physical_field("ring.monitor.adc_full_scale_ua", doc="PD current at ADC full scale", required=True, bounds=(0.0, 1e6)),
    assembly_physical_field("ring.monitor.adc_offset_codes", doc="ADC offset", level="ring", bounds=(-1e6, 1e6)),
    assembly_physical_field("ring.monitor.adc_gain_error_frac", doc="ADC gain error", level="ring", bounds=(-1.0, 1.0)),
    assembly_physical_field("ring.monitor.adc_inl_lsb", doc="ADC INL", bounds=(0.0, 1e4)),
    assembly_physical_field("ring.monitor.adc_dnl_lsb", doc="ADC DNL", bounds=(0.0, 1e4)),
    assembly_physical_field("ring.monitor.input_noise_pa_per_rt_hz", doc="input-referred current noise density", bounds=(0.0, 1e6)),
    assembly_physical_field("ring.monitor.flicker_corner_hz", doc="1/f corner", bounds=(0.0, 1e9)),
    assembly_physical_field("ring.monitor.adc_ref_tempco_ppm_per_k", doc="tempco of the ADC reference about 25 degC, at the temperature "
      "of ring.monitor.adc_ref_site", bounds=(-1e4, 1e4)),
    assembly_setting("ring.monitor.adc_ref_site", "enum", "where the monitor ADC reference sits, i.e. the temperature its tempco "
      "sees: package_base = thermal.t_base_k + thermal.xpu_rise_k (a converter on its own die beside the PIC; its "
      "own dissipation is not modelled); monitor_pd = each ring's PD observer (one converter per ring, next to its "
      "PD)", enum=("package_base", "monitor_pd"), default="package_base"),
    assembly_physical_field("ring.monitor.pga_gains", "list_float", "PGA gain steps", level="global"),
    assembly_physical_field("ring.monitor.adc_mux.channels_per_adc", "int", "rings per converter: ring n on converter n // C; they share "
      "its DNL and INL; round_robin needs C x integration window <= the ADC period", bounds=(1, 64)),
    assembly_setting("ring.monitor.adc_mux.order", "enum", "mux order", enum=("round_robin", "bank"), default="round_robin"),
    # monitor details read by mrm.plant.sensing
    assembly_physical_field("ring.monitor.baseline_ua", doc="analog baseline current subtracted before the PGA and ADC (PAT-2 i_os,det); "
      "absent -> 0", bounds=(0.0, 1e6)),
    assembly_setting("ring.monitor.stuck_flagged", "bool", "a stuck converter clears monitor_valid; false = silent",
      default=True),
    assembly_setting("ring.monitor.flicker_band_min_hz", "float", "lowest pole of the 1/f noise synthesis (mrm.plant.sensing)",
      default=1e-3),
    assembly_setting("ring.monitor.reference_tap.present", "bool", "reference-tap PD on the bus before the bank; not built in the "
      "engine yet: true is refused when the plant is built (docs/reference/HOW-A-RUN-WORKS.md, 'Features not built yet')", default=False),
    assembly_physical_field("ring.monitor.reference_tap.coupling_frac", doc="bus power fraction tapped to the reference PD",
      required_if=assembly_condition("ring.monitor.reference_tap.present", True), bounds=(0.0, 1.0)),
    assembly_physical_field("ring.monitor.reference_tap.responsivity_a_per_w", doc="reference PD responsivity (absent: the drop PD's)",
      bounds=(0.0, 2.0)),
    assembly_physical_field("ring.monitor.reference_tap.dark_i0_na", doc="reference PD dark current (absent: the drop PD's)",
      bounds=(0.0, 1e4)),

    # ring.bias_dac
    assembly_physical_field("ring.bias_dac.bits", "int", "bias DAC bits", required=True, bounds=(1, 32)),
    assembly_physical_field("ring.bias_dac.v_min_v", doc="bias range low end (printed LIGHTMATTER_2026 axis)", required=True, bounds=(-5.0, 10.0)),
    assembly_physical_field("ring.bias_dac.v_max_v", doc="bias range high end", required=True, bounds=(-5.0, 10.0)),
    assembly_physical_field("ring.bias_dac.update_rate_hz", doc="bias DAC update rate", tick="rate", bounds=(0.0, 1e10)),
    assembly_physical_field("ring.bias_dac.latency_s", doc="bias DAC latency (the only place this delay is stated)", required=True,
      tick="period", bounds=(0.0, 1.0)),
    assembly_physical_field("ring.bias_dac.slew_v_per_s", doc="bias slew limit", bounds=(0.0, 1e15)),
    assembly_physical_field("ring.bias_dac.settle_tau_s", doc="bias settle filter", bounds=(0.0, 1.0)),
    assembly_physical_field("ring.bias_dac.noise_rms_codes", doc="bias DAC output noise", bounds=(0.0, 1e6)),

    # driver
    assembly_physical_field("driver.output_resistance_ohm", doc="driver output resistance", bounds=(0.0, 1e4)),
    assembly_physical_field("driver.static_power_mw", doc="driver static power", bounds=(0.0, 1e3)),
    assembly_physical_field("driver.energy_per_transition_fj", doc="driver energy per transition", bounds=(0.0, 1e5)),
    assembly_physical_field("driver.swing_pp_v", doc="junction peak-to-peak swing", level="ring", bounds=(0.0, 10.0)),
    assembly_setting("driver.site", "str", "layout site of the driver"),
    assembly_setting("driver.level_convention", "enum", "NRZ levels: centered (bias +- Vpp/2) or one_sided (bias - Vpp and bias)",
      enum=("centered", "one_sided"), default="centered", per_world=True),

    # temp sensors
    assembly_physical_field("temp_sensors", "table", "temperature sensors", level="global", fields=_SENSOR_FIELDS,
      table_kind="list"),

    # layout, array
    assembly_physical_field("layout.ring_pitch_um", doc="ring pitch of the default straight bank", bounds=(1.0, 1e4), level="global"),
    assembly_physical_field("layout.sites", "table", "named sites {name: {x_um, y_um, kind}}; rings default to ring<i> on a "
      "line at ring_pitch_um", level="global", fields=_SITE_FIELDS, table_kind="map"),
    assembly_physical_field("array.n_rings", "int", "rings per bank", required=True, level="global", bounds=(1, 256)),
    assembly_physical_field("array.bus_order", "list_int", "order of the rings along the bus (default: identity)", level="global"),
    assembly_physical_field("array.heater_total_power_max_w", doc="die heater power limit", bounds=(0.0, 100.0)),
    assembly_physical_field("array.heater_supply_current_max_a", doc="die heater supply current limit", bounds=(0.0, 100.0)),

    # controller I/F
    # bind.<channel> - who drives that actuator channel (the port binding) - the controller or the scenario
    assembly_setting("controller_interface.update_rate_hz", "float", "controller rate (a whole number of ticks)", tick="rate"),
    assembly_setting("controller_interface.bind.tx.heater", "enum", "who drives tx.heater", enum=("controller",),
      default="controller"),
    assembly_setting("controller_interface.bind.tx.bias", "enum", "who drives tx.bias", enum=("scenario", "controller"),
      default="scenario"),
    assembly_setting("controller_interface.bind.laser.tune", "enum", "who drives laser.tune", enum=("scenario", "controller"),
      default="scenario"),
    assembly_setting("controller_interface.bind.tx.assignment", "enum", "who drives tx.assignment (the line of each ring)",
      enum=("scenario", "controller"), default="scenario"),
    assembly_setting("controller_interface.bind.datapath.bitstat_threshold", "enum", "who drives datapath.bitstat_threshold",
      enum=("controller", "scenario"), default="controller"),
    assembly_setting("controller_interface.bind.monitor.pga_select", "enum", "who drives monitor.pga_select",
      enum=("controller", "scenario"), default="controller"),
    assembly_setting("controller_interface.expose", "list_str", "sensor channels the controller may read (default: all bound)"),
    assembly_setting("controller_interface.knowledge", "list_str", "knowledge tokens: what the controller may know (for example "
      "model_nominal)"),
    assembly_setting("controller_interface.schedule", "enum", "simultaneous: each controller edge updates every ring; round_robin: "
      "edge j updates ring j % N", enum=("simultaneous", "round_robin"), default="simultaneous"),
    assembly_setting("controller_interface.on_out_of_range", "enum", "an out-of-range controller command is clipped, or raises an "
      "error", enum=("clip", "error"), default="clip"),
    assembly_setting("controller_interface.tick_jitter_s", "float", "largest delay of a controller edge from its nominal tick"),

    # controller
    assembly_setting("controller.name", "str", "registry name or module:Class"),
    assembly_setting("controller.params", "map", "controller parameters (validated by the controller)"),

    # scenario
    assembly_setting("scenario.name", "str", "registry name"),
    assembly_setting("scenario.stack", "list_str", "scenario stack"),
    assembly_setting("scenario.params", "map", "scenario parameters (validated by the scenario registry)"),
    assembly_setting("scenario.time_compression", "float", "speed-up of the slow exogenous signals (ramps, drift) only; never of "
      "the plant time constants or the controller rate", default=1.0),
    assembly_setting("scenario.ambient_c", "float", "constant ambient when no scenario sets it"),
    assembly_setting("scenario.bias_v", "float", "absolute bias when the scenario owns tx.bias",
      forbidden_if=assembly_condition("controller_interface.bind.tx.bias", "controller")),
    assembly_setting("scenario.bias_offset_v", "float", "additive bias offset (always allowed)"),
    assembly_setting("scenario.aggressor", "map", "aggressor heat source (power into the thermal model)"),
    assembly_setting("scenario.target", "map", "aggressor target at the victim ring {units: resonance | temperature, trajectory, "
      "...}; the aggressor power waveform is calibrated to meet it"),
    assembly_setting("scenario.external_reflection", "map", "external reflection at the bus output {r_db, phase_drift_rad_per_s}; "
      "not built: the engine does not read it"),

    # metrics
    assembly_setting("metrics.reloma_definition", "enum", "relOMA definition: oma_over_pin (relOMA = OMA / P_in)",
      enum=("oma_over_pin",), default="oma_over_pin"),
    assembly_setting("metrics.ber_sample_period_s", "float", "LIGHTMATTER_2026 instrument interval", default=2.0),
    assembly_setting("metrics.lock_threshold_pm", "float", "lock excursion threshold"),
    assembly_setting("metrics.hysteresis_pm", "float", "excursion hysteresis"),
    assembly_setting("metrics.allowed_assignments", "enum", "which ring-to-line assignments count as correct",
      enum=("fixed", "cyclic", "any"), default="fixed"),
    assembly_setting("metrics.lock_reference", "enum", "reference of the lock error: the line, the oracle operating point, or "
      "metrics.lock_target_pm (mrm.sim.metrics)", enum=("line", "oracle", "target"), default="line"),
    assembly_setting("metrics.lock_target_pm", "float", "lock-error reference detuning (pm) when metrics.lock_reference is target"),

    # experiment
    assembly_setting("experiment.kind", "enum", "experiment type",
      enum=("run", "sweep", "mc", "compare", "robust", "acceptance", "locked_steady_state"), default="run"),
    assembly_setting("experiment.duration_s", "float", "simulated duration"),
    assembly_setting("experiment.batch", "int", "batch size B"),
    assembly_setting("experiment.n_mc", "int", "Monte Carlo worlds"),
    assembly_setting("experiment.seeds.device", "int", "device (variation) seed base"),
    assembly_setting("experiment.seeds.uncertainty", "int", "world seed base"),
    assembly_setting("experiment.seeds.noise", "int", "noise seed base"),
    assembly_setting("experiment.seeds.scenario", "int", "scenario seed base"),
    assembly_setting("experiment.uncertainty", "enum", "how to choose each device’s uncertain design values", enum=("nominal", "sample", "lhs"),
      default="sample"),
    assembly_setting("experiment.variation", "enum", "per-device variation on or off", enum=("off", "sample"), default="sample"),
    assembly_setting("experiment.grid", "map", "sweep grid {path: [values]}"),
    assembly_setting("experiment.controllers", "list_str", "controllers of a compare experiment"),
    # experiment-layer keys read by mrm.sim.experiment.
    # the defaults equal mrm.sim.experiment.EXTENSION_KEYS (the experiment hash uses the resolved options).
    # mrm.sim.experiment validates every value below again, and the open subtrees experiment.record / corners / self_reference / acceptance (OPEN_PREFIXES).
    assembly_setting("experiment.start", "enum", "start state: cold (code_min, reset protocol, cold lags), cold_settled (code_min, "
      "settled, branch_low), warm (steady-state lock codes, settled, branch_high); default: the scenario's ResetSpec",
      enum=("cold", "cold_settled", "warm")),
    assembly_setting("experiment.n_threads", "int", "kernel worker threads (default os.cpu_count())"),
    assembly_setting("experiment.score_from_s", "float", "the metrics accumulate from this time (runner score_from_s)"),
    assembly_setting("experiment.convergence_certificate", "str", "run directory whose time-compression convergence certificate "
      "covers this compressed scenario and plant"),
    assembly_setting("experiment.compression_factors", "list_float", "time-compression factors of the convergence experiment",
      default=(1.0, 10.0, 100.0)),
    assembly_setting("experiment.histogram", "bool", "detuning histogram accumulators", default=False),
    assembly_setting("experiment.oracle", "bool", "in-kernel oracle (OMA penalty, lock_reference oracle)", default=True),
    assembly_setting("experiment.p_in_w", "float", "locked_steady_state: power per line at the chip (default the plant's own)"),
    assembly_setting("experiment.max_worlds_per_plant", "int", "largest B in one Plant (Monte Carlo chunk)", default=512),
    assembly_setting("experiment.rank_metrics", "list_str", "compare: world metrics to rank by (lower is better; "
      "mrm.sim.experiment.RANKABLE)"),

    # datapath
    assembly_physical_field("datapath.bitrate_gbps", doc="line rate (LIGHTMATTER_2026: 50 Gb/s NRZ)", bounds=(0.0, 1000.0)),
    assembly_physical_field("datapath.bitstat_window_bits", "int", "bit-statistics window", bounds=(1, 1 << 20)),
    assembly_physical_field("datapath.error_count_period_s", doc="error-counter period (LIGHTMATTER_2026: 2.0 s)", tick="period", bounds=(0.0, 1e4)),
    assembly_physical_field("datapath.error_count_latency_s", doc="error-counter latency (the only place this delay is stated)",
      tick="period", bounds=(0.0, 1e4)),
    assembly_physical_field("datapath.transition_density", doc="mean transition density of the traffic", bounds=(0.0, 1.0)),
    # BER and bit-statistics hardware - absent -> the module constants of mrm.plant.datapath (LIGHTMATTER_2026 worst lane -12.8 dBm OMA at 1e-9, 3 dB link, 16 GHz sampler)
    assembly_physical_field("datapath.rx_sensitivity_oma_dbm", doc="receiver OMA sensitivity at datapath.ber_ref, per lane", level="ring",
      bounds=(-40.0, 10.0)),
    assembly_physical_field("datapath.ber_ref", doc="BER at which rx_sensitivity_oma_dbm is quoted", bounds=(1e-30, 0.5)),
    assembly_physical_field("datapath.link_loss_db", doc="loss from the TX bus output to the RX PD (the OMA reference planes)",
      bounds=(0.0, 60.0)),
    assembly_physical_field("datapath.ber_floor", doc="BER floor of the error counter", bounds=(0.0, 0.5)),
    assembly_physical_field("datapath.bitstat_bw_ghz", doc="bandwidth of the bit-rate sampler of the bit statistics",
      bounds=(0.0, 1000.0)),
    assembly_physical_field("datapath.bitstat_noise_pa_per_rt_hz", doc="input noise density of the bit-rate sampler (absent: the monitor "
      "TIA density)", bounds=(0.0, 1e6)),
]
