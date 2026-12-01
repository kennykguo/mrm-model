# define the names, array layout, and meanings of compiled simulation values.
# the kernel carries fixed run parameters in KParams P and mutable arrays in KState S.
# this registry defines their field order and the row constants used to address packed state blocks.
# B counts worlds, N rings, and L laser lines.
# for example, `S.ring_float[b, RF_T_RING, n]` is ring n's temperature in K.
# ring blocks have shape `(B, rows, N)` for float, integer, flag, and boolean values.
# world blocks have shape `(B, rows)`.
# the line block has shape `(B, rows, L)`.
# other KState arrays have their shapes beside their entries.
# each entry records meaning, units, lifetime, writer, and input dependencies.
# `state` survives across steps.
# `tick` is a recalculated intermediate.
# `ctrl_io` can reach the controller.
# `truth` is for scoring and inspection.
# `cache` stores an exact reusable result.
# `counter` is diagnostic only.
# `frozen` is set during build or controller binding.
# `unused` reserves a layout position.
# the detailed field conventions are on the record classes.
# prefixes identify subsystems — mo monitor, ts temperature sensor, rb heater readback, dp data path, bi bias, he heater, th thermal, sh self-heating, las laser, sc scenario, jt junction table, ph phase, drv driver, and au step policy.
# mp holds metric parameters and m holds metric accumulators.
# FIFO suffixes fv, fr, and fm mean queued values, release ticks, and head/count.
# fobs and fact are fast-kernel I/O.
# sat counts clipped commands.
# the variable-map generator also reads these records.
# preserve names, order, and metadata when changing comments.
# a layout change needs a cleared Numba cache through `tools/clear_numba_cache.py`.
# the kernel compares its compiled layout signature with this registry to reject stale layouts.

from __future__ import annotations

from dataclasses import dataclass

__all__ = ["Var", "Block", "Arr", "Param", "ParamGroup", "Section", "ShRow", "BLOCKS", "BLOCK_BY_KEY", "KSTATE",
           "KSTATE_NAMES", "KPARAM_GROUPS", "KPARAMS", "KPARAMS_NAMES", "SECTIONS", "SECTION_KEYS", "MODULES",
           "SH_ROWS", "TRUTH_SOURCES", "OBS_SOURCES", "ACT_TARGETS", "TRUTH_SYMBOLS", "OBS_SYMBOLS", "ACT_SYMBOLS",
           "METRIC_SYMBOLS", "KINDS", "index_constants", "layout_signature",
           "RF", "RI", "R8", "RB", "WI", "WF", "LF"]

KINDS = {
    "state": "carried from one step to the next",
    "tick": "computed again in every step (or at every controller edge)",
    "cache": "exact speed cache (a key and its value); no effect on results",
    "counter": "counter or diagnostic for the run report",
    "ctrl_io": "controller input or output (sensor release, command registers)",
    "truth": "Truth or metric input; never reaches a controller",
    "frozen": "written once when the plant is built; the kernel only reads it",
    "unused": "in the layout, but no code reads or writes it",
}

# module aliases of `updated_by` (`controller` is the controller's own step / fast_kernel, not a module)
MODULES = {
    "kernel": "mrm.sim.kernel", "metrics": "mrm.sim.metrics", "plant": "mrm.plant.plant",
    "initial_state": "mrm.plant.bank.initial_state",
    "electrical": "mrm.plant.electrical", "phase": "mrm.plant.phase", "optics": "mrm.plant.optics",
    "datapath": "mrm.plant.datapath", "io": "mrm.plant.io", "laser": "mrm.plant.laser",
    "sensing": "mrm.plant.sensing", "thermal": "mrm.plant.thermal", "selfheat": "mrm.plant.selfheat",
    "generators": "mrm.scenarios.generators", "rng": "mrm.core.rng", "timing": "mrm.core.timing",
}


# one named stage in the event order of the compiled plant step.
@dataclass(frozen=True)
class Section:
    key: str
    title: str
    what: str


# stages follow one step from tick k to k + h.
# build and reset establish fixed parameters and initial conditions before time stepping.
SECTIONS = (
    Section("build", "Plant build", "mrm.plant.bank.engine_records.assembly_engine_records packs PlantParams into KParams and allocates KState (once per run)."),
    Section("reset", "Reset", "mrm.plant.bank.initial_state.assembly_reset_device_state (and Plant.solver_settled_thermal_state) write the initial values of a run."),
    Section("edge", "Controller edge", "At a controller edge: fast kernel, sensor release, observation packing, "
            "controller step, clip and push of the command, next edge."),
    Section("latch", "Commands latched", "Commands whose latch tick is k leave the controller pipeline and reach the "
            "DAC command inputs and the other registers."),
    Section("scenario", "Scenario", "The scenario signals at k and k + h; the controller-reset fault."),
    Section("laser", "Laser lines", "Line frequencies and powers, the turn-on ramp and the chip input loss."),
    Section("data", "Data path", "Ones density, driver enable, transition density, swing and bias offset; the bit "
            "pattern of the tick."),
    Section("fault", "Fault mask", "The fault flags of the scenario and the dac_glitch code offset."),
    Section("bias", "Bias DAC", "Latch, fast-kernel offset, latency FIFO, code transfer, noise, slew and settle."),
    Section("nrz", "NRZ levels", "The junction reverse voltage of the two NRZ levels."),
    Section("optics_in", "Optics inputs", "Ring optics at the previous ring temperature (phases, loss, coupling), "
            "the thermo-optic slope, the junction capacitance and the bounds of the self-heating solve."),
    Section("activity", "Data-activity heat", "Junction and driver heat of the data traffic."),
    Section("thermal_in", "Thermal inputs",
      "The source powers of the thermal system at the start and end of the step."),
    Section("substep", "Substep length", "The step length h (1 tick, or a power of two at the auto policy) and the "
            "values of the previous step that the auto rules compare."),
    Section("heater_split", "Heater TCR split", "The heater-resistor temperature without this step's own heater "
            "power, and the self gain."),
    Section("heater", "Heater DAC path", "Latch, fast-kernel offset, latency FIFO, glitch, code transfer, slew and "
            "settle, driver law with the heater TCR, supply limit."),
    Section("thermal", "Thermal and self-heating step", "The implicit thermal step with the self-heating solve of "
            "every ring in bus order; the optics walk runs inside it."),
    Section("sense_in", "Sensor inputs", "PD power, bus power, PD and ADC temperature, dark current, declared line, "
            "OMA and BER of the interval."),
    Section("sensors", "Sensors",
      "Monitor ADC, error counter, temperature sensors and heater readback of each tick of the step."),
    Section("truth", "Truth", "Ground truth of the state at k + h (never seen by a controller)."),
    Section("oracle", "Oracle", "The best achievable relOMA (on its period)."),
    Section("metrics", "Metrics and records", "Streaming metric accumulators and decimated records."),
    Section("bookkeeping", "Step bookkeeping", "Detuning rate of the step, step and tick counters."),
    Section("never", "No writer", "No code writes this value."),
)
SECTION_KEYS = tuple(s.key for s in SECTIONS)


# a space-separated name list as a tuple ("" gives ()).
def _split(s: str) -> tuple:
    return tuple(s.split()) if s else ()


# one named row in a packed state block, or metadata reused by an array record.
# `kind` states its lifetime and role.
# `updated_by` gives a section key and the functions that write it.
# `depends_on` lists source values.
# omit the previous value of the row itself because state kind already implies memory.
# dependency prefixes identify block rows, S arrays, selfheat rows, P parameters, pp parameter-group fields, Truth fields, or actuator commands.
# a note starting with `uncertain:` marks a dependency that was not fully established.
# `symbol` is optional LaTeX.
# `const` overrides the generated index name.
@dataclass(frozen=True)
class Var:

    name: str
    meaning: str
    unit: str
    kind: str
    updated_by: str
    depends_on: tuple = ()
    note: str = ""
    init: str = ""
    const: str | None = None        # index-constant name when it is not PREFIX + NAME.upper()
    symbol: str = ""                # LaTeX symbol (the variable map renders it - "" when none is natural)


# build a compact state-row record.
# `by` gives the writer description.
# `deps` is a space-separated list of dependency names.
# the helper turns that list into an immutable tuple.
def F(name, meaning, unit, kind, by, deps="", note="", init="", const=None, sym="") -> Var:
    return Var(name, meaning, unit, kind, by, _split(deps), note, init, const, sym)


# named rows inside one KState array with a shared dtype and element shape.
# `shape` describes one row.
# `prefix` generates index-constant names and `count` names the row-count constant.
# field order is the compiled row order.
@dataclass(frozen=True)
class Block:
    key: str             # the KState field name and the depends_on prefix - ring_float, ring_int, ..., line_float
    title: str
    meaning: str
    shape: str           # shape of one row, e.g. "(B, N)"
    dtype: str
    prefix: str          # index-constant prefix, e.g. "RF_"
    count: str           # name of the row-count constant, e.g. "NRF"
    fields: tuple

    # the row names in layout order.
    @property
    def names(self) -> tuple:
        return tuple(f.name for f in self.fields)

    # return the row index name, using its explicit override or this block prefix.
    def const(self, f: Var) -> str:
        return f.const or self.prefix + f.name.upper()

    # map each row name to its position in the block.
    @property
    def index(self) -> dict:
        return {n: i for i, n in enumerate(self.names)}


# state blocks
# search for a row's index constant in the kernel to find its readers and writers.

RF = Block("ring_float", "Per-ring floats S.ring_float", "Float values of each ring (B, NRF, N).",
           "(B, N)", "float64", "RF_", "NRF", (
    # bias DAC path
    F("bi_ys", "Bias DAC voltage after the slew limit, at the end of the tick.", "V", "state",
      "bias: electrical.physics_slew_and_settle_row, electrical.physics_settling_over_idle_ticks", "ring_float.bi_vt P.bi_slew P.bi_settle P.dt",
      init="mrm.plant.bank.initial_state.assembly_reset_device_state: the transfer voltage of the initial bias code"),
    F("bi_yo", "Bias DAC voltage after the settle filter, at the end of the tick.", "V", "state",
      "bias: electrical.physics_slew_and_settle_row, electrical.physics_settling_over_idle_ticks",
      "ring_float.bi_ys ring_float.bi_vt P.bi_settle P.dt",
      init="mrm.plant.bank.initial_state.assembly_reset_device_state: the transfer voltage of the initial bias code"),
    F("bi_hold", "Bias DAC noise voltage. It is drawn on the redraw ticks and held between them.", "V", "state",
      "bias: rng.normal", "P.bi_noise P.bi_vmin P.bi_vmax P.bi_bits P.bi_key P.bi_noise_per"),
    F("bi_vt", "Target voltage of the bias DAC: the code transfer plus the held noise.", "V", "tick",
      "bias: kernel._world_loop", "ring_float.bi_vt0 ring_float.bi_hold"),
    F("bi_vavg", "Tick-average bias voltage at the junction, with the scenario bias offset (reverse positive).", "V",
      "tick", "bias: electrical.physics_slew_and_settle_row",
      "ring_float.bi_vt ring_float.bi_ys ring_float.bi_yo P.bi_slew P.bi_settle P.dt ring_float.boff",
      init="mrm.plant.bank.initial_state.assembly_reset_device_state: the transfer voltage of the initial bias code", sym=r"V_{\mathrm{bias}}"),
    F("bi_vend", "Bias voltage at the end of the tick, with the scenario bias offset.", "V", "tick",
      "bias: kernel._world_loop", "ring_float.bi_yo ring_float.boff", note="Written, not read by the kernel."),
    # heater DAC path
    F("he_ys", "Heater drive after the slew limit, at the end of the tick (normalized drive of the driver law).", "1",
      "state", "heater: electrical.physics_slew_and_settle_row, electrical.physics_settling_over_idle_ticks",
      "ring_float.he_ut P.he_slew P.he_settle P.dt", init="mrm.plant.bank.initial_state.assembly_reset_device_state: the drive of the initial heater code"),
    F("he_yo", "Heater drive after the settle filter, at the end of the tick.", "1", "state",
      "heater: electrical.physics_slew_and_settle_row, electrical.physics_settling_over_idle_ticks",
      "ring_float.he_ys ring_float.he_ut P.he_settle P.dt", init="mrm.plant.bank.initial_state.assembly_reset_device_state: the drive of the initial heater code"),
    F("he_ut", "Target drive of the heater DAC code (DAC bit errors and INL bow included).", "1", "tick",
      "heater: electrical.physics_normalized_dac_drive",
      "ring_int.he_code P.he_bits P.he_bit_err P.he_bow",
      note="Computed again only when the code changes (ring_int.he_tcode).",
      init="mrm.plant.bank.initial_state.assembly_reset_device_state: the drive of the initial heater code"),
    F("he_uavg", "Tick-average heater drive after slew and settling.", "1", "tick", "heater: electrical.physics_slew_and_settle_row",
      "ring_float.he_ut ring_float.he_ys ring_float.he_yo P.he_slew P.he_settle P.dt"),
    F("he_p", "Electrical power of the heater (tick average), after the supply limit.", "W", "state",
      "heater: electrical.solver_heater_power_row, electrical.physics_apply_supply_limits", "ring_float.he_uavg ring_float.he_tpre "
      "ring_float.he_g P.he_law P.he_r0 P.he_alpha P.he_t0 P.he_vfs P.he_ifs P.he_pfs P.he_vcomp P.he_pmax P.he_imax",
      note="The next step reads it as the held heater input of the other rings' heater split (S.th_u0).", sym=r"P_H"),
    F("he_v", "Heater voltage, after the supply limit.", "V", "tick",
      "heater: electrical.solver_heater_power_row, electrical.physics_apply_supply_limits", "ring_float.he_uavg ring_float.he_tpre "
      "ring_float.he_g P.he_law P.he_r0 P.he_alpha P.he_t0 P.he_vfs P.he_ifs P.he_pfs P.he_vcomp P.he_pmax P.he_imax",
      sym=r"V_H"),
    F("he_i", "Heater current, after the supply limit.", "A", "tick",
      "heater: electrical.solver_heater_power_row, electrical.physics_apply_supply_limits", "ring_float.he_uavg ring_float.he_tpre "
      "ring_float.he_g P.he_law P.he_r0 P.he_alpha P.he_t0 P.he_vfs P.he_ifs P.he_pfs P.he_vcomp P.he_pmax P.he_imax",
      sym=r"I_H"),
    F("he_r", "Heater resistance with the TCR at the end-of-tick heater temperature.", "ohm", "tick",
      "heater: electrical.solver_heater_power_row",
      "ring_float.he_p ring_float.he_tpre ring_float.he_g P.he_r0 P.he_alpha P.he_t0",
      note="Written, not read by the kernel.", sym=r"R_H"),
    F("he_tpre", "Heater-resistor observer temperature without this step's own heater power.", "K", "tick",
      "heater_split: kernel._heater_split_all",
      "S.th_x S.th_u0 S.th_u1 world_float.t_base1 P.th_a P.th_c0 P.th_c1 P.th_lag_src P.th_obs_ptr P.th_heater_obs "
      "P.th_heater_src P.th_src_scale"),
    F("he_g", "Self gain from this step's heater power to its heater-resistor observer.", "K/W", "tick",
      "heater_split: kernel._thermal_gains",
      "P.th_c0 P.th_c1 P.th_lag_src P.th_obs_ptr P.th_heater_obs P.th_heater_src P.th_src_scale"),
    # thermal and self-heating
    F("p_prev",
      "Absorbed optical power of the ring at the end of the previous step (input of its waveguide heat source).", "W",
      "state", "thermal: kernel._world_loop", "ring_float.p_new", note="0 when self-heating is off.",
      init="Plant.solver_settled_thermal_state keeps the settled value; else 0"),
    F("t_branch", "Start temperature of the next self-heating root search (the branch the ring is on).", "K",
      "state", "thermal: kernel._world_loop", "ring_float.t_new ring_float.t_ring",
      init="mrm.plant.bank.initial_state.assembly_reset_device_state: -inf (cold branch) or +inf (hot branch, branch_high)"),
    F("t_ring", "Mode-weighted ring temperature at the end of the step.", "K", "state", "thermal: kernel._world_loop",
      "ring_float.t_new S.th_t_obs P.th_ring_obs", note="With self-heating it is the solved root (ring_float.t_new); "
      "without, the ring observer of the thermal system.", init="mrm.plant.bank.initial_state.assembly_reset_device_state: the base temperature",
      sym=r"T_{\mathrm{ring}}"),
    F("t_heater", "Temperature of the heater-resistor observer at the end of the step.", "K", "state",
      "thermal: kernel._world_loop", "S.th_t_obs P.th_heater_obs", init="mrm.plant.bank.initial_state.assembly_reset_device_state: the base temperature",
      sym=r"T_H"),
    F("p_new", "Absorbed optical power of the ring solved in this step (every line, order and direction).", "W",
      "tick", "thermal: kernel._implicit_step_eng, kernel.eng_pabs",
      "S.th_x S.th_u0 S.th_u1 world_float.t_base1 ring_float.p_prev ring_float.t_branch ring_float.pmax ring_float.d2p "
      "selfheat.p_in selfheat.p1 selfheat.tref selfheat.s0 selfheat.beta "
      "selfheat.phi0r selfheat.phi1r selfheat.a0 selfheat.a1 selfheat.e0 selfheat.e1 selfheat.k2t selfheat.k2d "
      "selfheat.trt selfheat.dpl selfheat.psi selfheat.t2 P.th_a P.th_c0 P.th_c1 "
      "P.th_ring_obs P.bus_order P.sh_max_iter P.sh_tol P.sh_n_outer P.au_n_outer P.use_tcmt P.m_orders",
      note="Not converged: the power that puts the ring at the returned temperature (counted in world_int.n_fail)."),
    F("t_new", "Ring temperature solved in this step (root of the implicit self-heating equation).", "K", "tick",
      "thermal: kernel._implicit_step_eng, kernel._solve_ring_eng",
      "S.th_x S.th_u0 S.th_u1 world_float.t_base1 ring_float.p_prev ring_float.t_branch ring_float.pmax ring_float.d2p "
      "selfheat.p_in selfheat.p1 selfheat.tref selfheat.s0 selfheat.beta "
      "selfheat.phi0r selfheat.phi1r selfheat.a0 selfheat.a1 selfheat.e0 selfheat.e1 selfheat.k2t selfheat.k2d "
      "selfheat.trt selfheat.dpl selfheat.psi selfheat.t2 P.th_a P.th_c0 P.th_c1 "
      "P.th_ring_obs P.bus_order P.sh_max_iter P.sh_tol P.sh_n_outer P.au_n_outer P.use_tcmt P.m_orders",
      init="mrm.plant.bank.initial_state.assembly_reset_device_state: the base temperature"),
    F("pmax", "Upper bound of the absorbed power. It brackets the self-heating root.", "W", "tick",
      "optics_in: optics.physics_bound_absorbed_power_temperature_response",
      "selfheat.p_in selfheat.t2 selfheat.k2t selfheat.k2d selfheat.a0 selfheat.a1 selfheat.e0 selfheat.e1 selfheat.s0 "
      "selfheat.beta selfheat.dpl P.dt_max_k"),
    F("d2p", "Bound of the second derivative of the absorbed power over the ring temperature.", "W/K^2", "tick",
      "optics_in: optics.physics_bound_absorbed_power_temperature_response",
      "selfheat.p_in selfheat.t2 selfheat.k2t selfheat.k2d selfheat.a0 selfheat.a1 selfheat.e0 selfheat.e1 selfheat.s0 "
      "selfheat.beta selfheat.dpl P.dt_max_k"),
    F("dpdt", "Bound of the slope of the absorbed power over the ring temperature.", "W/K", "tick",
      "optics_in: optics.physics_bound_absorbed_power_temperature_response",
      "selfheat.p_in selfheat.t2 selfheat.k2t selfheat.k2d selfheat.a0 selfheat.a1 selfheat.e0 selfheat.e1 selfheat.s0 "
      "selfheat.beta selfheat.dpl P.dt_max_k",
      note="Written, not read by the kernel."),
    # junction and NRZ
    F("v_lo", "Junction reverse voltage of NRZ level 0.", "V", "tick", "nrz: electrical.physics_binary_voltage_levels_row",
      "ring_float.bi_vavg ring_float.swing_v P.drv_level", sym=r"V_0"),
    F("v_hi", "Junction reverse voltage of NRZ level 1 (the higher reverse voltage).", "V", "tick",
      "nrz: electrical.physics_binary_voltage_levels_row", "ring_float.bi_vavg ring_float.swing_v P.drv_level", sym=r"V_1"),
    F("cj", "Charge-equivalent junction capacitance over the NRZ swing.", "F", "tick",
      "optics_in: kernel.swing_capacitance_row", "ring_float.v_lo ring_float.v_hi P.jt_grid P.jt_c P.jt_cum P.ph_ring",
      sym=r"C_j"),
    F("rs", "Junction series resistance (mean of the two NRZ levels).", "ohm", "tick", "optics_in: kernel._world_loop",
      "S.junction", sym=r"R_s"),
    F("pj", "Data-activity heat in the junction.", "W", "tick", "activity: electrical.physics_switching_heat_row",
      "ring_float.cj ring_float.swing_v ring_float.td ring_float.en ring_float.rs P.dp_bitrate P.drv_r_out",
      sym=r"P_{\mathrm{junc}}"),
    F("pd", "Data-activity heat in the driver.", "W", "tick", "activity: electrical.physics_switching_heat_row",
      "ring_float.td ring_float.en P.dp_bitrate P.drv_p_static P.drv_e_tr", sym=r"P_{\mathrm{drv}}"),
    # data path inputs of the step
    F("rho", "Realized ones density of the bits of the tick (the NRZ level weight the optics use).", "1", "tick",
      "data: datapath.physics_transmit_pattern_for_world",
      "ring_float.dens ring_bool.dp_on ring_int.dp_bitpos P.dp_mode P.dp_bpt_i P.dp_bpt_f P.dp_words P.dp_pre "
      "P.dp_period P.dp_key_pat"),
    F("dens", "Ones density of the lane from the scenario (signal data.ones_density).", "1", "tick",
      "data: kernel._world_loop", "S.sc_v0", init="mrm.plant.bank.initial_state.assembly_reset_device_state: the scenario value at k0"),
    F("td", "Transition density of the lane from the scenario (signal data.transition_density).", "1", "tick",
      "data: kernel._world_loop", "S.sc_v0"),
    F("swing", "Swing scale from the scenario (signal data.swing_scale).", "1", "tick", "data: kernel._world_loop",
      "S.sc_v0", note="Written, not read by the kernel (ring_float.swing_v holds the applied swing)."),
    F("en", "Driver enable from the scenario: 1 sends data, 0 is idle.", "1", "tick", "data: kernel._world_loop",
      "S.sc_v0"),
    F("boff", "Bias voltage offset from the scenario (an offset on tx.bias).", "V", "tick",
      "data: kernel._world_loop", "S.sc_v0"),
    F("bias_v", "Reserved row.", "V", "unused", "never:"),
    F("glitch", "Reserved row.", "code", "unused", "never:"),
    # sensor inputs
    F("p_pd", "Optical power at the monitor PD: the CW drop port, every line and order, NRZ averaged.", "W", "tick",
      "sense_in: kernel._world_loop", "selfheat.r_drop_sum ring_float.ppd_prev",
      note="In a multi-tick substep the tick values are interpolated from ring_float.ppd_prev to selfheat.r_drop_sum.",
      sym=r"P_{\mathrm{drop}}"),
    F("p_bg", "Bus power at the ring input summed over the lines (reference of the PD stray light).", "W", "tick",
      "sense_in: kernel._world_loop", "selfheat.rl_pin"),
    F("t_pd", "Temperature of the monitor PD observer (or the ring temperature when the system has no PD observer).",
      "K", "state", "sense_in: kernel._world_loop", "S.th_t_obs P.th_pd_obs ring_float.t_ring",
      init="mrm.plant.bank.initial_state.assembly_reset_device_state: the base temperature", sym=r"T_{\mathrm{PD}}"),
    F("oma", "Bus-output OMA of the declared line: |P_out,1 - P_out,0|.", "W", "tick",
      "sense_in: kernel._world_loop", "selfheat.rl_pout1 selfheat.rl_pout0 ring_int.decl", sym=r"\mathrm{OMA}"),
    F("dp_lam", "Expected errors accumulated in the open error-counting period (Poisson mean).", "count", "state",
      "sensors: datapath.physics_accumulate_errors_from_ber_for_world", "ring_float.ber ring_int.dp_nb P.dp_err_period"),
    F("mu1", "Ideal monitor code of NRZ level 1 for the bit-statistics sampler.", "code", "tick",
      "edge: sensing.physics_monitor_level_statistics_row",
      "selfheat.r_drop_sum1 ring_float.p_bg ring_float.t_pd ring_float.t_adc ring_int.pga P.mo_pr P.mo_pw P.mo_pga",
      sym=r"\mu_1"),
    F("mu0", "Ideal monitor code of NRZ level 0 for the bit-statistics sampler.", "code", "tick",
      "edge: sensing.physics_monitor_level_statistics_row",
      "selfheat.r_drop_sum0 ring_float.p_bg ring_float.t_pd ring_float.t_adc ring_int.pga P.mo_pr P.mo_pw P.mo_pga",
      sym=r"\mu_0"),
    F("sig1", "Noise of a level-1 bit sample at the sampler bandwidth.", "code", "tick",
      "edge: sensing.physics_monitor_level_statistics_row", "selfheat.r_drop_sum1 ring_float.p_bg ring_float.t_pd ring_float.t_adc "
      "ring_int.pga P.mo_pr P.mo_pw P.mo_pga P.mo_shot P.dp_bs_tau P.dp_bs_stia P.dp_rin", sym=r"\sigma_1"),
    F("sig0", "Noise of a level-0 bit sample at the sampler bandwidth.", "code", "tick",
      "edge: sensing.physics_monitor_level_statistics_row", "selfheat.r_drop_sum0 ring_float.p_bg ring_float.t_pd ring_float.t_adc "
      "ring_int.pga P.mo_pr P.mo_pw P.mo_pga P.mo_shot P.dp_bs_tau P.dp_bs_stia P.dp_rin", sym=r"\sigma_0"),
    # truth and the oracle
    F("oracle", "Oracle relOMA: the best relOMA over a detuning scan, among open-loop-stable points.", "1", "truth",
      "oracle: kernel._oracle_a",
      "ring_float.t_ring ring_float.rho ring_int.decl line_float.lam selfheat.phi0r selfheat.phi1r selfheat.a0 "
      "selfheat.a1 selfheat.e0 selfheat.e1 selfheat.psi selfheat.k2t selfheat.k2d selfheat.trt selfheat.dpl "
      "selfheat.s0 selfheat.beta selfheat.tref selfheat.rl_pin P.fwhm_hz P.z_opt_self P.use_tcmt P.m_orders "
      "P.oracle_on P.oracle_period",
      note="Evaluated every P.oracle_period ticks; held between."),
    F("oracle_unr", "Oracle relOMA without the stability restriction.", "1", "truth", "oracle: kernel._oracle_a",
      "ring_float.t_ring ring_float.rho ring_int.decl line_float.lam selfheat.phi0r selfheat.phi1r selfheat.a0 "
      "selfheat.a1 selfheat.psi selfheat.k2t selfheat.k2d selfheat.trt selfheat.dpl "
      "P.fwhm_hz P.use_tcmt P.m_orders P.oracle_on P.oracle_period"),
    F("det", "Detuning of the declared line: resonance (order nearest the line, mean of the two NRZ levels) minus "
      "the line wavelength. Positive is red of the line.", "m", "truth", "truth: kernel._truth_a",
      "ring_float.t_ring selfheat.tref selfheat.s0 selfheat.beta selfheat.phi0r selfheat.phi1r selfheat.dpl "
      "ring_int.decl line_float.lam S.junction P.ph_ring",
      sym=r"\lambda_r - \lambda_L"),
    F("ber", "Instantaneous BER of the declared line from its OMA.", "1", "truth",
      "sense_in: datapath.physics_receiver_bit_error_probability", "ring_float.oma P.dp_link_t P.dp_oma_sens P.dp_q_ref P.dp_ber_floor",
      sym=r"\mathrm{BER}"),
    F("bits", "Bits sent in this step, for the metrics (set to 0 after them).", "count", "tick",
      "sensors: kernel._world_loop", "ring_int.dp_nb"),
    F("p_abs", "Absorbed optical power of the ring at the end of the step (Truth p_abs_w).", "W", "truth",
      "truth: kernel._truth_a", "selfheat.r_abs_sum", init="Plant.solver_settled_thermal_state keeps the settled value",
      sym=r"P_{\mathrm{abs}}"),
    F("swing_v", "Junction swing V_hi - V_lo applied in this tick (first the driver swing times the scenario "
      "scale, then the clamped levels).", "V", "tick", "data: kernel._world_loop",
      "P.drv_swing S.sc_v0 ring_float.v_hi ring_float.v_lo",
      note="Written twice per step: the requested swing before the NRZ levels, the applied swing after them.",
      sym=r"V_1 - V_0"),
    # values of the previous step (auto policy and substep interpolation)
    F("ppd_prev", "Monitor PD power at the end of the previous step.", "W", "state", "sensors: kernel._world_loop",
      "selfheat.r_drop_sum"),
    F("tpd_prev", "Reserved row.", "K", "unused", "never:"),
    F("lamres_prev", "Resonance wavelength at the end of the previous step (for the detuning rate of the auto policy).",
      "m", "state", "substep: kernel._world_loop", "truth.lam_res_m"),
    F("pabs_prev", "Absorbed power at the end of the previous step (for the P_abs rule of the auto policy).", "W",
      "state", "substep: kernel._world_loop", "ring_float.p_abs"),
    F("t_sens_prev", "Reserved row.", "K", "unused", "never:"),
    F("pbg_prev", "Reserved row.", "W", "unused", "never:"),
    F("bi_vt0", "Transfer voltage of the bias DAC code (without noise).", "V", "tick",
      "bias: electrical.physics_bias_drive_target", "ring_int.bi_code P.bi_bits P.bi_bit_err P.bi_bow P.bi_vmin P.bi_vmax",
      note="Computed again only when the code changes (ring_int.bi_tcode)."),
    F("i_dark", "Dark current of the monitor PD at the PD temperature.", "A", "tick",
      "sense_in: sensing.physics_photodiode_dark_current", "ring_float.t_pd P.mo_pw", sym=r"I_{\mathrm{dark}}"),
    F("t_adc",
      "Temperature of the monitor ADC reference: the package base, or the PD observer (ring.monitor.adc_ref_site).",
      "K", "tick", "sense_in: kernel._world_loop", "ring_float.t_pd world_float.t_base1 P.mo_adc_site",
      init="mrm.plant.bank.initial_state.assembly_initial_adc_temperatures", sym=r"T_{\mathrm{ADC}}"),
))

RI = Block("ring_int", "Per-ring integers S.ring_int", "Integer values of each ring (B, NRI, N).",
           "(B, N)", "int64", "RI_", "NRI", (
    F("bi_reg", "Latched bias DAC register (the applied code, channel tx.bias.applied).", "code", "ctrl_io",
      "bias: electrical.physics_latch_command_row",
      "ring_int.bi_cmd ring_bool.val_b ring_int.bi_pend ring_int8.bi_has ring_int.bi_last P.bi_min_upd P.bi_bits",
      init="mrm.plant.bank.initial_state.assembly_reset_device_state: the scenario bias at k0, or the given code"),
    F("bi_pend", "Bias command that waits for the DAC update-rate limit.", "code", "state",
      "bias: electrical.physics_latch_command_row", "ring_int.bi_cmd ring_bool.val_b"),
    F("bi_last", "Tick of the last write of the bias register.", "tick", "state", "bias: electrical.physics_latch_command_row",
      "ring_int.bi_cmd ring_bool.val_b P.bi_min_upd"),
    F("bi_code", "Bias code at the output of the DAC latency FIFO.", "code", "tick", "bias: electrical.physics_delay_register_row",
      "ring_int.bi_eff S.bi_fifo P.bi_lat"),
    F("bi_cmd", "Bias command of this tick: the latched controller command, or the scenario bias converted to a "
      "code when the scenario owns tx.bias.", "code", "tick", "latch: io.io_latch_actuator_registers",
      "S.act_popped P.act_map S.sc_v0 P.bias_ctrl P.bi_vmin P.bi_vmax P.bi_bits",
      note="Also written in section bias (kernel._world_loop) when P.bias_ctrl == 0."),
    F("bi_eff", "Bias register plus the fast-kernel offset, clipped to the code range.", "code", "tick",
      "bias: kernel._world_loop", "ring_int.bi_reg S.fact P.fast_on P.bi_bits"),
    F("he_reg", "Latched heater DAC register (the applied code, channel tx.heater.applied).", "code", "ctrl_io",
      "heater: electrical.physics_latch_command_row",
      "ring_int.he_cmd ring_bool.val_h ring_int.he_pend ring_int8.he_has ring_int.he_last P.he_min_upd P.he_lo P.he_hi",
      init="mrm.plant.bank.initial_state.assembly_reset_device_state: code_min or the given warm-start code"),
    F("he_pend", "Heater command that waits for the DAC update-rate limit.", "code", "state",
      "heater: electrical.physics_latch_command_row", "ring_int.he_cmd ring_bool.val_h"),
    F("he_last", "Tick of the last write of the heater register.", "tick", "state", "heater: electrical.physics_latch_command_row",
      "ring_int.he_cmd ring_bool.val_h P.he_min_upd"),
    F("he_code", "Heater code at the DAC: the latency FIFO output plus the dac_glitch offset, clipped.", "code",
      "tick", "heater: electrical.physics_delay_register_row", "ring_int.he_eff S.he_fifo P.he_lat ring_int.he_add P.he_bits"),
    F("he_cmd", "Heater command latched at this tick.", "code", "tick", "latch: io.io_latch_actuator_registers",
      "S.act_popped P.act_map"),
    F("he_add", "dac_glitch code offset of the scenario fault (0 without the fault).", "code", "tick",
      "fault: kernel._world_loop", "S.sc_v0 ring_int8.fault"),
    F("he_eff", "Heater register plus the fast-kernel offset, clipped to [code_min, code_max].", "code", "tick",
      "heater: kernel._world_loop", "ring_int.he_reg S.fact P.fast_on P.he_lo P.he_hi"),
    F("n_iter", "Ring evaluations of the self-heating solve in this step.", "count", "counter",
      "thermal: kernel._implicit_step_eng", "ring_float.t_new"),
    F("dp_bitpos", "Position of the lane in its PRBS sequence.", "index", "state", "data: datapath.physics_transmit_pattern_for_world",
      "P.dp_period P.dp_bpt_i P.dp_bpt_f ring_bool.dp_on", init="mrm.plant.bank.initial_state.assembly_reset_device_state: a uniform draw of P.dp_key_pat"),
    F("dp_ones", "Ones sent since the last controller edge (channel tx.ones_count).", "count", "ctrl_io",
      "data: kernel._world_loop", "ring_int.dp_n1", note="Set to 0 at each controller edge after the observation."),
    F("dp_bits", "Bits sent since the last controller edge (channel tx.bits).", "count", "ctrl_io",
      "data: kernel._world_loop", "ring_int.dp_nb", note="Set to 0 at each controller edge after the observation."),
    F("dp_n1", "Ones sent in this tick.", "count", "tick", "data: datapath.physics_transmit_pattern_for_world",
      "ring_float.dens ring_bool.dp_on ring_int.dp_bitpos P.dp_mode P.dp_bpt_i P.dp_bpt_f P.dp_words P.dp_pre "
      "P.dp_period P.dp_key_pat"),
    F("dp_nb", "Bits sent in this tick.", "count", "tick", "data: datapath.physics_transmit_pattern_for_world",
      "ring_bool.dp_on P.dp_mode P.dp_bpt_i P.dp_bpt_f P.dp_key_pat"),
    F("dp_err", "Latest released error count (held; channel rx.error_count).", "count", "ctrl_io",
      "edge: datapath.io_release_error_counts_for_world", "S.dp_fv S.dp_fr S.dp_fm"),
    F("bs_above", "Bit-statistics samples above the threshold in the latest window (channel "
      "datapath.bitstat_above).", "count", "ctrl_io", "edge: datapath.physics_monitor_bit_window_for_world",
      "ring_float.dens ring_float.mu1 ring_float.mu0 ring_float.sig1 ring_float.sig0 ring_int.bs_thr "
      "ring_int.dp_bitpos P.dp_win_bits P.dp_mode P.dp_words P.dp_pre "
      "P.dp_period P.dp_key_dp"),
    F("bs_n1", "Ones in the latest bit-statistics window (known to the transmitter).", "count", "counter",
      "edge: datapath.physics_monitor_bit_window_for_world", "ring_float.dens ring_int.dp_bitpos P.dp_win_bits P.dp_mode P.dp_key_dp"),
    F("bs_a1", "Above-threshold samples of the ones in the latest window.", "count", "counter",
      "edge: datapath.physics_monitor_bit_window_for_world", "ring_float.mu1 ring_float.sig1 ring_int.bs_thr ring_int.bs_n1 P.dp_key_dp"),
    F("bs_a0", "Above-threshold samples of the zeros in the latest window.", "count", "counter",
      "edge: datapath.physics_monitor_bit_window_for_world",
      "ring_float.mu0 ring_float.sig0 ring_int.bs_thr ring_int.bs_n1 P.dp_win_bits P.dp_key_dp"),
    F("mo_count", "Monitor samples released at the last edge (channel tx.monitor.count).", "count", "ctrl_io",
      "edge: sensing.io_release_monitor_row", "S.mo_fv S.mo_fr S.mo_fm P.mo_lat"),
    F("mo_latest", "Latest released monitor ADC code (held; channel tx.monitor.latest).", "code", "ctrl_io",
      "edge: sensing.io_release_monitor_row", "S.mo_fv S.mo_fr S.mo_fm P.mo_lat"),
    F("rb_v", "Latest released heater-voltage readback code (held; channel heater.readback_v).", "code", "ctrl_io",
      "edge: sensing.io_release_heater_readback_row", "S.rb_fv S.rb_fr S.rb_fm"),
    F("rb_i", "Latest released heater-current readback code (held; channel heater.readback_i).", "code", "ctrl_io",
      "edge: sensing.io_release_heater_readback_row", "S.rb_fv S.rb_fr S.rb_fm"),
    F("assign", "tx.assignment register: the line the controller declares for the ring (-1 none).", "index",
      "ctrl_io", "latch: io.io_latch_actuator_registers", "S.act_popped P.act_map",
      init="mrm.plant.bank.initial_state.assembly_reset_device_state: -1, or the channel's init value"),
    F("bs_thr", "datapath.bitstat_threshold register (monitor codes).", "code", "ctrl_io", "latch: io.io_latch_actuator_registers",
      "S.act_popped P.act_map", init="mrm.plant.bank.initial_state.assembly_reset_device_state: the channel's init value"),
    F("pga", "monitor.pga_select register (index into the PGA gains).", "index", "ctrl_io", "latch: io.io_latch_actuator_registers",
      "S.act_popped P.act_map", init="mrm.plant.bank.initial_state.assembly_reset_device_state: the channel's init value"),
    F("order", "Longitudinal order of the resonance nearest the declared line.", "index", "truth",
      "truth: kernel._truth_a", "ring_float.t_ring selfheat.tref selfheat.s0 selfheat.beta selfheat.phi0r "
      "selfheat.phi1r selfheat.dpl ring_int.decl", sym=r"m"),
    F("line_on", "Line the ring sits on within the wrong-line window (-1 none).", "index", "truth",
      "truth: kernel._truth_a",
      "ring_float.t_ring selfheat.tref selfheat.s0 selfheat.beta selfheat.phi0r selfheat.phi1r selfheat.dpl "
      "selfheat.fwhm P.wrong_window"),
    F("decl", "Declared line of the ring: tx.assignment when valid, else channel_plan.ring_to_line.", "index",
      "tick", "sense_in: kernel._declared_line_a", "ring_int.assign P.ring_to_line P.n_lines",
      init="mrm.plant.bank.initial_state.assembly_reset_device_state: P.ring_to_line"),
    F("fast_seen", "Release tick of the last monitor sample the fast kernel received.", "tick", "state",
      "edge: kernel._fast_tick_a", "S.mo_fr P.fast_on", init="mrm.plant.bank.initial_state.assembly_reset_device_state: -1"),
    F("he_tcode", "Heater code whose transfer is in ring_float.he_ut (cache key).", "code",
      "cache", "heater: kernel._world_loop", "ring_int.he_code", init="mrm.plant.bank.initial_state.assembly_reset_device_state: -1 (no key)"),
    F("bi_tcode", "Bias code whose transfer is in ring_float.bi_vt0 (cache key).", "code", "cache",
      "bias: kernel._world_loop", "ring_int.bi_code", init="mrm.plant.bank.initial_state.assembly_reset_device_state: -1 (no key)"),
))

R8 = Block("ring_int8", "Per-ring int8 flags S.ring_int8", "Small integer flags of each ring (B, NR8, N).",
           "(B, N)", "int8", "R8_", "NR8", (
    F("bi_has", "1 when a bias command waits for the DAC update-rate limit.", "flag", "state",
      "bias: electrical.physics_latch_command_row", "ring_int.bi_cmd ring_bool.val_b P.bi_min_upd"),
    F("he_has", "1 when a heater command waits for the DAC update-rate limit.", "flag", "state",
      "heater: electrical.physics_latch_command_row", "ring_int.he_cmd ring_bool.val_h P.he_min_upd"),
    F("he_flags",
      "Heater driver flags of the tick: compliance, current runaway, supply limit (FLAG_* of mrm.plant.electrical).",
      "flag", "tick", "heater: electrical.solver_heater_power_row, electrical.physics_apply_supply_limits",
      "ring_float.he_uavg ring_float.he_p ring_float.he_v ring_float.he_i P.he_vcomp P.he_pmax P.he_imax",
      note="Written, not read by the kernel."),
    F("jflags", "Junction-model flags of the tick (bias outside the junction grid).", "flag", "tick",
      "optics_in: phase.physics_evaluate_binary_ring_optical_inputs_with_workspace", "ring_float.v_lo ring_float.v_hi P.jt_grid",
      note="Written, not read by the kernel."),
    F("lflags", "NRZ level flags of the tick (forward clip, grid clip).", "flag", "tick",
      "nrz: electrical.physics_binary_voltage_levels_row", "ring_float.bi_vavg ring_float.swing_v",
      note="Written, not read by the kernel."),
    F("fault", "Fault mask of the ring (FAULT_* bits: adc_drop, adc_stuck, adc_saturate, dac_glitch).", "flag",
      "tick", "fault: sensing.packing_ring_fault_flags", "S.sc_v0"),
    F("mo_sampled", "Monitor sample result of the tick: 0 none, 1 queued, 2 lost to a full FIFO.", "flag", "tick",
      "sensors: sensing.physics_monitor_tick_row", "P.mo_period P.mo_phase S.mo_fm"),
    F("rb_sampled", "Readback sample result of the tick: 0 none, 1 queued, 2 lost to a full FIFO.", "flag", "tick",
      "sensors: sensing.physics_heater_readback_tick_row", "P.rb_period S.rb_fm"),
    F("dp_new", "Reserved row.", "flag", "unused", "never:"),
))

RB = Block("ring_bool", "Per-ring booleans S.ring_bool", "Boolean values of each ring (B, NRB, N).",
           "(B, N)", "bool", "RB_", "NRB", (
    F("val_h", "True when a heater command latched at this tick.", "flag", "tick", "latch: io.io_latch_actuator_registers",
      "S.act_popped P.act_map"),
    F("val_b", "True when a bias command is valid at this tick (latched, or the scenario bias).", "flag", "tick",
      "latch: io.io_latch_actuator_registers", "S.act_popped P.act_map P.bias_ctrl"),
    F("dp_on", "True when the lane sends data (scenario driver enable).", "flag", "tick", "data: kernel._world_loop",
      "S.sc_v0"),
    F("err_valid", "True when a new error count was released at the edge (channel rx.error_count_valid).", "flag",
      "ctrl_io", "edge: datapath.io_release_error_counts_for_world", "S.dp_fr S.dp_fm"),
    F("mo_valid", "False when a fault masked a released monitor sample (channel monitor_valid).", "flag", "ctrl_io",
      "edge: sensing.io_release_monitor_row", "S.mo_fv S.mo_fr S.mo_fm", init="mrm.plant.bank.initial_state.assembly_reset_device_state: True"),
    F("mo_over", "True when a released monitor sample clipped at an ADC rail (channel adc_overrange).", "flag",
      "ctrl_io", "edge: sensing.io_release_monitor_row", "S.mo_fv S.mo_fr S.mo_fm"),
    F("mo_new", "True when at least one monitor sample was released at the edge.", "flag", "ctrl_io",
      "edge: sensing.io_release_monitor_row", "S.mo_fr S.mo_fm"),
    F("rb_new", "True when a heater readback was released at the edge.", "flag", "ctrl_io",
      "edge: sensing.io_release_heater_readback_row", "S.rb_fr S.rb_fm"),
    F("wrong", "True when the ring sits on a line that is not its declared line.", "flag", "truth",
      "truth: kernel._truth_a", "ring_int.line_on ring_int.decl P.assign_mode P.n_lines"),
    F("popped", "True when a heater command latched at this tick (input of the slew metric).", "flag", "tick",
      "latch: kernel._world_loop", "ring_bool.val_h"),
    F("err_new", "True when an error count was queued at this tick.", "flag", "tick",
      "sensors: datapath.physics_accumulate_errors_from_ber_for_world", "P.dp_err_period", note="Written, not read by the kernel."),
))

WI = Block("world_int", "Per-world integers S.world_int", "Integer values of each world (B, NWI).",
           "(B,)", "int64", "WI_", "NWI", (
    F("edge_next", "Tick of the next controller edge.", "tick", "state", "edge: kernel._advance_edge_a",
      "world_int.edge_idx P.phase P.period P.jitter P.key_sched", init="mrm.plant.bank.initial_state.assembly_reset_device_state: the first edge at or after k0"),
    F("edge_idx", "Index of the next controller edge, counted from the controller phase.", "index", "state",
      "edge: kernel._advance_edge_a", "P.period P.phase", init="mrm.plant.bank.initial_state.assembly_reset_device_state"),
    F("k_reset", "Tick of the last reset (start of the laser turn-on ramp).", "tick", "state",
      "reset: initial_state.assembly_reset_device_state", "", note="Only mrm.plant.bank.initial_state.assembly_reset_device_state writes it."),
    F("n_fail", "Self-heating solves that did not converge (run total).", "count", "counter",
      "thermal: kernel._implicit_step_eng", "ring_float.t_new"),
    F("pipe_over", "Commands lost because the controller pipeline was full (run total).", "count", "counter",
      "edge: kernel._push_act_a", "S.pipe_meta"),
    F("mon_lost", "Monitor samples dropped at release because more than M arrived (run total).", "count", "counter",
      "edge: sensing.io_release_monitor_row", "S.mo_fm"),
    F("mon_fifo_lost", "Monitor samples lost to a full ADC FIFO (run total).", "count", "counter",
      "sensors: kernel._world_loop", "ring_int8.mo_sampled"),
    F("bs_new", "Reserved row.", "count", "unused", "never:"),
    F("oracle_next", "Tick after which the oracle runs again.", "tick", "state", "oracle: kernel._world_loop",
      "P.oracle_period P.oracle_on", init="mrm.plant.bank.initial_state.assembly_reset_device_state: k0"),
    F("pending_edge", "Python path: the edge tick at which the kernel stopped for the Python controller (-1 none).",
      "tick", "ctrl_io", "edge: kernel._world_loop", "world_int.edge_next", init="mrm.plant.bank.initial_state.assembly_reset_device_state: -1"),
    F("ctrl_reset", "1 when a scenario controller-reset fault waits for the next controller edge.", "flag", "state",
      "scenario: kernel._world_loop", "S.sc_v0 world_int.ctrl_reset_prev",
      note="Served (and set to 0) at the next edge of a compiled controller."),
    F("ctrl_reset_prev", "Level of the controller-reset fault signal at the previous tick (rising-edge detection).",
      "flag", "state", "scenario: kernel._world_loop", "S.sc_v0"),
    F("n_substeps", "Plant steps run (run total).", "count", "counter", "bookkeeping: kernel._world_loop", ""),
    F("n_ticks", "Ticks run (run total).", "count", "counter", "bookkeeping: kernel._world_loop", "world_int.last_h"),
    F("sat_total", "Command elements clipped to their channel range (run total).", "count", "counter",
      "edge: kernel._push_act_a, io.validation_clip_actuator_codes", "S.act P.act_map"),
    F("temp_lost", "Temperature-sensor samples lost to a full FIFO (run total).", "count", "counter",
      "sensors: kernel._world_loop", "S.ts_sampled"),
    F("rb_lost", "Heater readback samples lost to a full FIFO (run total).", "count", "counter",
      "sensors: kernel._world_loop", "ring_int8.rb_sampled"),
    F("err_lost", "Reserved row.", "count", "unused", "never:"),
    F("sub_h_max", "Largest multi-tick substep of the auto policy (run maximum).", "tick", "counter",
      "bookkeeping: kernel._world_loop", "world_int.last_h"),
    F("fast_calls", "Fast-kernel calls (run total).", "count", "counter", "edge: kernel._fast_tick_a", "S.mo_fr"),
    F("sh_iter", "Ring evaluations of the self-heating solve (run total).", "count", "counter",
      "thermal: kernel._world_loop", "ring_int.n_iter"),
    F("last_h", "Length h of the previous step: 1 tick at the fixed policy; at the auto policy the largest power of "
      "two that the rules of kernel._auto_substep_a allow (at most double the previous one).", "tick", "state",
      "bookkeeping: kernel._world_loop, kernel._auto_substep_a",
      "P.policy P.au_max_pow P.au_max_det P.au_pabs_tol P.fast_on world_float.rate_m_per_tick ring_float.p_abs "
      "ring_float.pabs_prev "
      "world_int.edge_next S.pipe_meta S.pipe_ticks P.reset_protocol P.ramp_ticks world_int.k_reset "
      "world_int.oracle_next P.oracle_on "
      "P.bi_noise_per P.bi_noise S.sc_vp S.sc_v0 S.sc_v1 S.sc_va P.sc_sig_i P.sc_comp_i P.sc_comp_f "
      "P.sc_tab P.rec_i S.rec_idx S.rec_cnt P.mp_i S.m_ai ring_int.he_reg ring_int8.he_has S.he_fifo ring_float.he_ys "
      "ring_float.he_yo ring_float.he_ut "
      "ring_int.bi_reg ring_int8.bi_has S.bi_fifo ring_float.bi_ys ring_float.bi_yo ring_float.bi_vt ring_int.he_add "
      "ring_bool.val_h ring_int.he_cmd ring_bool.val_b ring_int.bi_cmd",
      note="h itself is a local value of the step; the step length decides the thermal coefficient table, the "
           "per-tick sensor loop and the counters below."),
    F("sat_first_tick", "Tick of the first out-of-range command element (-1 none).", "tick", "counter",
      "edge: kernel._first_out_of_range_a", "S.act P.act_map", init="mrm.plant.bank.initial_state.assembly_reset_device_state: -1"),
    F("sat_first_elem", "act_i64 index of the first out-of-range command element.", "index", "counter",
      "edge: kernel._first_out_of_range_a", "S.act P.act_map"),
    F("sat_first_val", "Value of the first out-of-range command element.", "code", "counter",
      "edge: kernel._first_out_of_range_a", "S.act P.act_map"),
))

WF = Block("world_float", "Per-world floats S.world_float", "Float values of each world (B, NWF).",
           "(B,)", "float64", "WF_", "NWF", (
    F("t_base0", "Base temperature with the XPU rise at the reset tick.", "K", "state", "reset: initial_state.assembly_reset_device_state",
      "S.sc_v0", note="Only mrm.plant.bank.initial_state.assembly_reset_device_state writes it; the reference engine (kernel_ref) reads it."),
    F("t_base1", "Base temperature with the XPU rise at the end of the step (signals thermal.t_base_k + "
      "thermal.xpu_rise_k).", "K", "tick", "substep: kernel._world_loop", "S.sc_v1",
      init="mrm.plant.bank.initial_state.assembly_reset_device_state: the value at k0", sym=r"T_{\mathrm{base}}"),
    F("he_scale", "Supply-limit scale factor of the heater drives (1 below the limit).", "1", "tick",
      "heater: electrical.physics_apply_supply_limits", "ring_float.he_p ring_float.he_i P.he_pmax P.he_imax",
      note="Written, not read by the kernel."),
    F("rate_m_per_tick", "Largest resonance change per tick in the previous step (auto policy).", "m/tick", "state",
      "bookkeeping: kernel._world_loop", "truth.lam_res_m ring_float.lamres_prev", const="WF_RATE"),
    F("bi_scale", "Reserved row.", "1", "unused", "never:"),
    F("ramp", "Laser turn-on ramp factor of the laser_ramp reset protocol (0 to 1).", "1", "tick",
      "laser: kernel._world_loop", "world_int.k_reset P.ramp_ticks P.reset_protocol"),
    F("loss_key", "Scenario input-loss value whose factor is in world_float.loss_val (cache key).", "dB", "cache",
      "laser: kernel._world_loop", "S.sc_v0", init="mrm.plant.bank.initial_state.assembly_reset_device_state: nan (no key)"),
    F("loss_val", "Linear chip-input loss factor of the scenario, 10^(-dB/10).", "1", "tick",
      "laser: kernel._world_loop", "S.sc_v0", note="Computed again only when the scenario value changes."),
))

LF = Block("line_float", "Per-line floats S.line_float", "Float values of each laser line (B, NLF, L).",
           "(B, L)", "float64", "LF_", "NLF", (
    F("f", "Line frequency in this tick (static error, drift, random walk, scenario step and laser.tune).", "Hz",
      "tick", "laser: laser.physics_emit_laser_lines_for_world",
      "P.las_f0 P.las_frate P.las_frw P.las_rho_f P.las_module P.las_nmod P.las_grid_s P.las_depth P.las_tcomp "
      "P.las_key_drift P.dt line_float.df line_float.tune_hz S.las_cache_j S.las_wlo S.las_whi", sym=r"f_L"),
    F("p", "Line power at the laser-module output in this tick (drift, random walk, RIN, scenario scale).", "W", "tick",
      "laser: laser.physics_emit_laser_lines_for_world", "P.las_p0 P.las_prate P.las_prw P.las_rho_p P.las_rin P.las_module P.las_nmod "
      "P.las_grid_s P.las_depth P.las_tcomp P.las_key_drift P.las_key_rin P.dt line_float.ps line_float.en_b "
      "S.las_cache_j S.las_wlo S.las_whi", sym=r"P_L"),
    F("pchip", "Line power at the chip input: module power x input transmission x scenario loss x ramp.", "W", "tick",
      "laser: kernel._world_loop", "line_float.p P.las_input_t world_float.loss_val world_float.ramp",
      sym=r"P_{L,\mathrm{chip}}"),
    F("lam", "Line wavelength c / f.", "m", "tick", "laser: kernel._world_loop", "line_float.f", sym=r"\lambda_L"),
    F("en", "Reserved row.", "1", "unused", "never:"),
    F("df", "Frequency offset of the line from the scenario (signal laser.dfreq_hz).", "Hz", "tick",
      "laser: kernel._world_loop", "S.sc_v0"),
    F("ps", "Power scale of the line: the scenario power step x the clipped enable factor.", "1", "tick",
      "laser: kernel._world_loop", "line_float.pdb_pow S.sc_v0"),
    F("tune_hz", "laser.tune frequency offset of the line.", "Hz", "tick", "laser: kernel._world_loop",
      "S.tune P.las_tune_lsb"),
    F("en_b", "1 when the line is on (scenario enable factor above 0).", "flag", "tick", "laser: kernel._world_loop",
      "S.sc_v0"),
    F("pdb_key", "Scenario power step (dB) whose factor is in line_float.pdb_pow (cache key).", "dB", "cache",
      "laser: kernel._world_loop", "S.sc_v0", init="mrm.plant.bank.initial_state.assembly_reset_device_state: nan (no key)"),
    F("pdb_pow", "Linear factor 10^(dB/10) of the scenario power step.", "1", "cache", "laser: kernel._world_loop",
      "line_float.pdb_key"),
))

BLOCKS = (RF, RI, R8, RB, WI, WF, LF)
BLOCK_BY_KEY = {b.key: b for b in BLOCKS}


# self-heating rows
# one named row packed into the self-heating optics workspace.
# `const` points to its index constant in optics or the kernel.
# when meaning is None, the variable-map generator reads the comment on that constant.
# shape, unit, lifetime, writer, and dependencies describe the row as for Var.
@dataclass(frozen=True)
class ShRow:
    name: str
    const: str
    shape: str
    unit: str
    kind: str
    updated_by: str
    depends_on: tuple = ()
    meaning: str | None = None
    note: str = ""
    symbol: str = ""


# build a packed self-heating row and split its dependency names into a tuple.
def R(name, const, shape, unit, kind, by, deps="", meaning=None, note="", sym="") -> ShRow:
    return ShRow(name, const, shape, unit, kind, by, _split(deps), meaning, note, sym)


SH_ROWS = (
    # inputs written by the kernel in section optics_in (at the previous ring temperature)
    R("p_in", "optics.SELF_HEATING_HEADER_INDEX_BUS_INPUT_POWER_OFFSET", "(B, L)", "W", "tick", "optics_in: kernel._world_loop", "line_float.pchip",
      sym=r"P_{\mathrm{bus,in}}"),
    R("t2", "optics.SELF_HEATING_RING_ROW_BUS_SEGMENT_POWER_TRANSMISSION", "(B, N)", "1", "frozen", "build: optics.packing_build_self_heating_optical_state",
      "pp.laser.bus_loss_per_m pp.layout.ring_spacing_on_bus_m pp.layout.bus_order",
      note="Set by mrm.plant.bank.engine_records.assembly_engine_records (phase.physics_bus_segment_power_transmission); not changed by the kernel."),
    R("p1", "optics.SELF_HEATING_RING_ROW_PROBABILITY_OF_ONE", "(B, N)", "1", "tick", "optics_in: kernel._world_loop", "ring_float.rho"),
    R("tref", "optics.SELF_HEATING_RING_ROW_REFERENCE_TEMPERATURE", "(B, N)", "K", "tick", "optics_in: kernel._world_loop", "ring_float.t_ring"),
    R("s0", "optics.SELF_HEATING_RING_ROW_REFERENCE_THERMAL_TUNING_SLOPE", "(B, N)", "m/K", "tick", "optics_in: phase.physics_rebase_thermal_tuning_coefficients",
      "ring_float.t_ring P.ph_ring", sym=r"s(T_{\mathrm{ring}})"),
    R("beta", "optics.SELF_HEATING_RING_ROW_RELATIVE_THERMAL_TUNING_CURVATURE", "(B, N)", "1/K", "tick", "optics_in: phase.physics_rebase_thermal_tuning_coefficients",
      "ring_float.t_ring P.ph_ring"),
    R("phi0r", "optics.SELF_HEATING_RING_LINE_ROW_LEVEL_ZERO_REFERENCE_ROUND_TRIP_PHASE", "(B, N, L)", "rad", "tick", "optics_in: phase.physics_evaluate_binary_ring_optical_inputs_with_workspace",
      "P.ph_ring line_float.lam ring_float.t_ring ring_float.v_lo P.jt_grid P.jt_dn", sym=r"\phi_{\mathrm{ref}}(V_0)"),
    R("phi1r", "optics.SELF_HEATING_RING_LINE_ROW_LEVEL_ONE_REFERENCE_ROUND_TRIP_PHASE", "(B, N, L)", "rad", "tick", "optics_in: phase.physics_evaluate_binary_ring_optical_inputs_with_workspace",
      "P.ph_ring line_float.lam ring_float.t_ring ring_float.v_hi P.jt_grid P.jt_dn", sym=r"\phi_{\mathrm{ref}}(V_1)"),
    R("a0", "optics.SELF_HEATING_RING_LINE_ROW_LEVEL_ZERO_ROUND_TRIP_FIELD_TRANSMISSION", "(B, N, L)", "1", "tick", "optics_in: phase.physics_evaluate_binary_ring_optical_inputs_with_workspace",
      "P.ph_ring line_float.lam ring_float.t_ring ring_float.t_heater ring_float.v_lo P.jt_grid P.jt_al",
      sym=r"a(V_0)"),
    R("a1", "optics.SELF_HEATING_RING_LINE_ROW_LEVEL_ONE_ROUND_TRIP_FIELD_TRANSMISSION", "(B, N, L)", "1", "tick", "optics_in: phase.physics_evaluate_binary_ring_optical_inputs_with_workspace",
      "P.ph_ring line_float.lam ring_float.t_ring ring_float.t_heater ring_float.v_hi P.jt_grid P.jt_al",
      sym=r"a(V_1)"),
    R("e0", "optics.SELF_HEATING_RING_LINE_ROW_LEVEL_ZERO_ABSORBED_SHARE_OF_INTRINSIC_LOSS", "(B, N, L)", "1", "tick", "optics_in: phase.physics_evaluate_binary_ring_optical_inputs_with_workspace",
      "P.ph_ring ring_float.t_ring ring_float.t_heater ring_float.v_lo P.jt_grid P.jt_al",
      sym=r"\eta_{\mathrm{heat}}(V_0)"),
    R("e1", "optics.SELF_HEATING_RING_LINE_ROW_LEVEL_ONE_ABSORBED_SHARE_OF_INTRINSIC_LOSS", "(B, N, L)", "1", "tick", "optics_in: phase.physics_evaluate_binary_ring_optical_inputs_with_workspace",
      "P.ph_ring ring_float.t_ring ring_float.t_heater ring_float.v_hi P.jt_grid P.jt_al",
      sym=r"\eta_{\mathrm{heat}}(V_1)"),
    R("psi", "optics.SELF_HEATING_RING_LINE_ROW_COUPLER_PHASE", "(B, N, L)", "rad", "frozen", "build: optics.packing_build_self_heating_optical_state", "",
      note="mrm.plant.bank.engine_records.assembly_engine_records passes no coupler phase, so it is 0 and the kernel does not change it."),
    R("k2t", "optics.SELF_HEATING_RING_LINE_ROW_THROUGH_COUPLER_POWER_COUPLING", "(B, N, L)", "1", "tick", "optics_in: phase.physics_evaluate_coupler_power_fractions", "P.ph_ring line_float.lam",
      note="Computed again only when a line wavelength changes (selfheat.lam_key).", sym=r"\kappa_t^2(\lambda_L)"),
    R("k2d", "optics.SELF_HEATING_RING_LINE_ROW_DROP_COUPLER_POWER_COUPLING", "(B, N, L)", "1", "tick", "optics_in: phase.physics_evaluate_coupler_power_fractions", "P.ph_ring line_float.lam",
      note="Computed again only when a line wavelength changes (selfheat.lam_key).", sym=r"\kappa_d^2(\lambda_L)"),
    R("trt", "optics.SELF_HEATING_RING_LINE_ROW_ROUND_TRIP_GROUP_DELAY", "(B, N, L)", "s", "tick", "optics_in: phase.physics_evaluate_binary_ring_optical_inputs_with_workspace",
      "P.ph_ring line_float.lam ring_float.t_ring", sym=r"\tau_{\mathrm{rt}}(\lambda_L)"),
    R("dpl", "optics.SELF_HEATING_RING_LINE_ROW_PHASE_RESONANCE_WAVELENGTH_DERIVATIVE", "(B, N, L)", "rad/m", "tick", "optics_in: kernel.dphi_dlamres",
      "line_float.lam S.junction selfheat.trt", sym=r"\mathrm{d}\phi/\mathrm{d}\lambda_r"),
    R("fwhm", "kernel.E_FWHM", "(B, N, L)", "m", "tick", "optics_in: kernel._world_loop", "line_float.lam P.fwhm_hz",
      meaning="Linewidth lam_l^2 fwhm_hz / c of every ring at every line (the wrong-line window of Truth).",
      note="Computed again only when a line wavelength changes (selfheat.lam_key).",
      sym=r"\Delta\lambda_{\mathrm{FWHM}}"),
    R("lam_key", "kernel.E_LAM", "(B, L)", "m", "cache", "optics_in: kernel.cache_update_laser_wavelengths", "line_float.lam",
      meaning="Line wavelengths that selfheat.k2t, selfheat.k2d and selfheat.fwhm were computed for (cache key; nan: "
      "none)."),
    # outputs of the optics walk (written by the commit of each ring in the thermal step)
    R("r_drop_sum", "optics.RING_OUTPUT_ROW_TOTAL_CLOCKWISE_DROP_POWER", "(B, N)", "W", "tick", "thermal: kernel.eng_commit",
      "selfheat.p_in selfheat.t2 selfheat.p1 selfheat.phi0r selfheat.phi1r selfheat.a0 selfheat.a1 selfheat.k2t "
      "selfheat.k2d selfheat.trt selfheat.psi ring_float.t_new P.bus_order "
      "P.use_tcmt P.m_orders", sym=r"P_{\mathrm{drop}}"),
    R("r_abs_sum", "optics.RING_OUTPUT_ROW_TOTAL_ABSORBED_POWER", "(B, N)", "W", "tick", "thermal: kernel.eng_commit",
      "selfheat.p_in selfheat.t2 selfheat.p1 selfheat.phi0r selfheat.phi1r selfheat.a0 selfheat.a1 selfheat.e0 "
      "selfheat.e1 selfheat.k2t selfheat.k2d selfheat.trt selfheat.psi ring_float.t_new "
      "P.bus_order P.use_tcmt P.m_orders", sym=r"P_{\mathrm{abs}}"),
    R("r_drop_sum1", "optics.RING_OUTPUT_ROW_LEVEL_ONE_TOTAL_CLOCKWISE_DROP_POWER", "(B, N)", "W", "tick", "thermal: kernel.eng_commit",
      "selfheat.p_in selfheat.t2 selfheat.phi1r selfheat.a1 selfheat.k2t selfheat.k2d selfheat.trt selfheat.psi "
      "ring_float.t_new P.bus_order"),
    R("r_drop_sum0", "optics.RING_OUTPUT_ROW_LEVEL_ZERO_TOTAL_CLOCKWISE_DROP_POWER", "(B, N)", "W", "tick", "thermal: kernel.eng_commit",
      "selfheat.p_in selfheat.t2 selfheat.phi0r selfheat.a0 selfheat.k2t selfheat.k2d selfheat.trt selfheat.psi "
      "ring_float.t_new P.bus_order"),
    R("rl_pin", "optics.RING_LINE_OUTPUT_ROW_INPUT_POWER", "(B, N, L)", "W", "tick", "thermal: kernel.eng_commit",
      "selfheat.p_in selfheat.t2 selfheat.p1 selfheat.phi0r selfheat.phi1r selfheat.a0 selfheat.a1 selfheat.k2t "
      "selfheat.k2d ring_float.t_new P.bus_order", sym=r"P_{\mathrm{in}}"),
    R("rl_thru1", "optics.RING_LINE_OUTPUT_ROW_LEVEL_ONE_THROUGH_POWER", "(B, N, L)", "W", "tick", "thermal: kernel.eng_commit",
      "selfheat.rl_pin selfheat.phi1r selfheat.a1 selfheat.k2t selfheat.k2d selfheat.trt selfheat.psi ring_float.t_new",
      sym=r"P_{\mathrm{thru}}(V_1)"),
    R("rl_thru0", "optics.RING_LINE_OUTPUT_ROW_LEVEL_ZERO_THROUGH_POWER", "(B, N, L)", "W", "tick", "thermal: kernel.eng_commit",
      "selfheat.rl_pin selfheat.phi0r selfheat.a0 selfheat.k2t selfheat.k2d selfheat.trt selfheat.psi ring_float.t_new",
      sym=r"P_{\mathrm{thru}}(V_0)"),
    R("rl_pout1", "optics.RING_LINE_OUTPUT_ROW_LEVEL_ONE_BUS_OUTPUT_POWER", "(B, N, L)", "W", "tick", "thermal: kernel.eng_commit",
      "selfheat.rl_thru1 selfheat.p1 selfheat.phi0r selfheat.phi1r selfheat.a0 selfheat.a1 selfheat.k2t selfheat.k2d "
      "selfheat.t2 ring_float.t_new P.bus_order",
      note="uncertain: the downstream rings that shape this value are summarized as the same rows (every ring "
           "after this one on the bus).", sym=r"P_1"),
    R("rl_pout0", "optics.RING_LINE_OUTPUT_ROW_LEVEL_ZERO_BUS_OUTPUT_POWER", "(B, N, L)", "W", "tick", "thermal: kernel.eng_commit",
      "selfheat.rl_thru0 selfheat.p1 selfheat.phi0r selfheat.phi1r selfheat.a0 selfheat.a1 selfheat.k2t selfheat.k2d "
      "selfheat.t2 ring_float.t_new P.bus_order",
      note="uncertain: the downstream rings that shape this value are summarized as the same rows (every ring "
           "after this one on the bus).", sym=r"P_0"),
    R("l_pout", "optics.LASER_LINE_OUTPUT_ROW_BUS_OUTPUT_POWER", "(B, L)", "W", "tick", "thermal: kernel.eng_commit",
      "selfheat.p_in selfheat.t2 selfheat.p1 selfheat.phi0r selfheat.phi1r selfheat.a0 selfheat.a1 selfheat.k2t "
      "selfheat.k2d ring_float.t_new P.bus_order",
      sym=r"P_{\mathrm{bus,out}}"),
)


# KState arrays
# one KState array with its shape, lifetime, writer, and dependencies.
# `block` links arrays whose internal rows are described by a Block.
# other arrays carry their meaning directly.
# symbols are optional display metadata.
@dataclass(frozen=True)
class Arr:
    name: str
    meaning: str
    unit: str
    shape: str
    kind: str
    updated_by: str
    depends_on: tuple = ()
    note: str = ""
    init: str = ""
    block: str | None = None
    symbol: str = ""


# build a KState array record and split its dependency names into a tuple.
def A(name, meaning, unit, shape, kind, by, deps="", note="", init="", block=None, sym="") -> Arr:
    return Arr(name, meaning, unit, shape, kind, by, _split(deps), note, init, block, sym)


# every KState array in the order of the namedtuple (kernel.KState).
# shapes - B worlds, N rings, L lines, S temperature sensors, M ADC samples per controller step, O thermal observers, Q thermal sources, X lag states, V scenario outputs, A act_i64 size, D FIFO depths.
KSTATE = (
    A("ring_float", RF.meaning, "", "(B, NRF, N)", "state", "", block="ring_float"),
    A("ring_int", RI.meaning, "", "(B, NRI, N)", "state", "", block="ring_int"),
    A("ring_int8", R8.meaning, "", "(B, NR8, N)", "state", "", block="ring_int8"),
    A("ring_bool", RB.meaning, "", "(B, NRB, N)", "state", "", block="ring_bool"),
    A("world_int", WI.meaning, "", "(B, NWI)", "state", "", block="world_int"),
    A("world_float", WF.meaning, "", "(B, NWF)", "state", "", block="world_float"),
    A("line_float", LF.meaning, "", "(B, NLF, L)", "state", "", block="line_float"),
    # laser
    A("las_cache_j", "Grid index of the cached Brownian values of the laser drift (-1 empty).", "index", "(B, 1)",
      "cache", "laser: laser.physics_emit_laser_lines_for_world", "P.las_grid_s P.las_tcomp", init="mrm.plant.bank.initial_state.assembly_reset_device_state: -1"),
    A("las_wlo", "Brownian values of the line and module drifts at grid point j.", "1", "(B, 2, L + n_mod)", "cache",
      "laser: laser.physics_emit_laser_lines_for_world", "P.las_key_drift P.las_grid_s P.las_depth"),
    A("las_whi", "Brownian values of the line and module drifts at grid point j + 1.", "1", "(B, 2, L + n_mod)",
      "cache", "laser: laser.physics_emit_laser_lines_for_world", "P.las_key_drift P.las_grid_s P.las_depth"),
    # error counter FIFO
    A("dp_fv", "Error-counter FIFO: queued error counts.", "count", "(B, N, D)", "state",
      "sensors: datapath.physics_accumulate_errors_from_ber_for_world", "ring_float.dp_lam P.dp_err_period P.dp_key_dp"),
    A("dp_fr", "Error-counter FIFO: release tick of each queued count.", "tick", "(B, N, D)", "state",
      "sensors: datapath.physics_accumulate_errors_from_ber_for_world", "P.dp_err_period P.dp_err_lat"),
    A("dp_fm", "Error-counter FIFO: [head, count].", "index", "(B, N, 2)", "state",
      "sensors: datapath.physics_accumulate_errors_from_ber_for_world, datapath.io_release_error_counts_for_world", "P.dp_err_period"),
    # DAC FIFOs
    A("bi_fifo", "Bias DAC latency FIFO (ring buffer by tick).", "code", "(B, N, D)", "state",
      "bias: electrical.physics_delay_register_row", "ring_int.bi_eff", init="mrm.plant.bank.initial_state.assembly_reset_device_state: the initial bias code"),
    A("he_fifo", "Heater DAC latency FIFO (ring buffer by tick; includes the thermal transport delay).", "code",
      "(B, N, D)", "state", "heater: electrical.physics_delay_register_row", "ring_int.he_eff",
      init="mrm.plant.bank.initial_state.assembly_reset_device_state: the initial heater code"),
    # thermal
    A("th_x", "Lag states of the thermal system (one first-order lag per source-observer pole).", "K", "(B, X)",
      "state", "thermal: kernel._implicit_step_eng, thermal.physics_advance_thermal_state_and_temperatures_for_world", "P.th_a P.th_c0 P.th_c1 S.th_u0 "
      "S.th_u1 ring_float.p_new P.th_lag_src P.th_lag_kind P.th_src_ring P.th_opt_lags P.th_src_scale",
      init="mrm.plant.bank.initial_state.assembly_reset_device_state: 0 (cold); Plant.solver_settled_thermal_state: the steady state"),
    A("th_t_obs", "Temperature of every thermal observer: rings, heaters, PDs, temperature sensors.", "K", "(B, O)",
      "state", "thermal: kernel._implicit_step_eng, thermal.physics_advance_thermal_state_and_temperatures_for_world",
      "S.th_x world_float.t_base1 P.th_obs_ptr P.th_lag_obs", init="mrm.plant.bank.initial_state.assembly_reset_device_state: the base temperature"),
    A("th_g", "Implicit self-heating gain of each observer in this step.", "K/W", "(B, O)", "tick",
      "thermal: kernel._implicit_step_eng", "P.th_c0 P.th_c1 P.th_lag_kind P.th_obs_ptr P.th_src_scale"),
    A("th_u0", "Power of every thermal source at the start of the step.", "W", "(B, Q)", "tick",
      "thermal_in: kernel._world_loop", "ring_float.pj ring_float.pd ring_float.he_p ring_float.p_prev S.sc_v0 "
      "P.th_junction_src P.th_driver_src P.th_heater_src P.th_wg_src P.th_agg_src",
      note="The heater sources are written again after the heater DAC path (section heater)."),
    A("th_u1", "Power of every thermal source at the end of the step (first-order hold).", "W", "(B, Q)", "tick",
      "thermal_in: kernel._world_loop", "ring_float.pj ring_float.pd ring_float.he_p ring_float.p_prev S.sc_v1 "
      "P.th_junction_src P.th_driver_src P.th_heater_src P.th_wg_src P.th_agg_src",
      note="The heater sources are written again after the heater DAC path (section heater)."),
    # optics
    A("selfheat_float", "Float rows of the self-heating optics of each world: the inputs, outputs and caches of every "
      "ring at every line (named rows: selfheat.*).", "", "(B, n_f)", "state", "optics_in: kernel._world_loop",
      note="Its named rows are listed separately (selfheat.*). Retired cache slots are reserved and unused.", init="mrm.plant.bank.initial_state.assembly_reset_device_state: the packed rows of the build"),
    A("junction",
      "Junction values of each NRZ level: [0] resonance shift, [1] junction capacitance, [2] series resistance.",
      "m, F, ohm", "(B, 3, N, 2)", "tick", "optics_in: phase.physics_evaluate_binary_ring_optical_inputs_with_workspace",
      "P.ph_ring ring_float.t_ring ring_float.v_lo ring_float.v_hi P.jt_grid P.jt_dn P.jt_al P.jt_c P.jt_rs"),
    # monitor
    A("mo_sf", "Monitor front-end float state per ring: integrator sums, noise variances, rc filter outputs (_SF_* of "
      "mrm.plant.sensing).", "A, A^2", "(B, N, 8)", "state", "sensors: sensing.physics_monitor_tick_row",
      "ring_float.p_pd ring_float.p_bg ring_float.t_pd ring_float.i_dark P.mo_pr P.mo_pw P.mo_afe P.mo_win P.mo_period "
      "P.mo_phase"),
    A("mo_si", "Monitor integer state per ring: primed flag, last code.", "code", "(B, N, 2)", "state",
      "sensors: sensing.physics_monitor_tick_row", "P.mo_period P.mo_phase"),
    A("mo_fx", "Monitor flicker-noise pole states.", "A", "(B, N, J)", "state", "sensors: sensing.physics_monitor_tick_row",
      "P.mo_fl P.mo_key_adc"),
    A("mo_fc", "Monitor flicker-noise pole coefficients in use.", "1", "(B, N, J)", "state",
      "sensors: sensing.physics_monitor_tick_row", "P.mo_fl"),
    A("mo_fv", "Monitor ADC FIFO: queued sample codes (with flag bits).", "code", "(B, N, D)", "state",
      "sensors: sensing.physics_monitor_tick_row", "ring_float.p_pd ring_float.p_bg ring_float.t_pd ring_float.t_adc "
      "ring_float.i_dark ring_int.pga ring_int8.fault S.mo_sf S.mo_fx P.mo_pr P.mo_pw P.mo_pga P.mo_cmax P.mo_shot "
      "P.mo_stuck P.mo_slot P.mo_key_adc P.mo_key_shot P.mo_key_dnl P.mo_afe P.mo_win P.mo_period P.mo_phase"),
    A("mo_fr", "Monitor ADC FIFO: release tick of each sample (sample tick + latency).", "tick", "(B, N, D)", "state",
      "sensors: sensing.physics_monitor_tick_row", "P.mo_lat P.mo_period P.mo_phase"),
    A("mo_fm", "Monitor ADC FIFO: [head, count].", "index", "(B, N, 2)", "state",
      "sensors: sensing.physics_monitor_tick_row, sensing.io_release_monitor_row", "P.mo_period P.mo_phase"),
    A("mo_samples", "Monitor samples released at the last edge (channel tx.monitor.samples).", "code", "(B, N, M)",
      "ctrl_io", "edge: sensing.io_release_monitor_row", "S.mo_fv S.mo_fr S.mo_fm P.mo_lat"),
    A("mo_ticks", "Sample tick of each released monitor sample (channel tx.monitor.sample_ticks).", "tick",
      "(B, N, M)", "ctrl_io", "edge: sensing.io_release_monitor_row", "S.mo_fr S.mo_fm P.mo_lat"),
    # temperature sensors
    A("ts_st", "Temperature-sensor conversion state: [sum of T over the window, ticks].", "K, tick", "(B, S, 2)",
      "state", "sensors: sensing.physics_temperature_sensor_tick_row", "S.ts_in P.ts_period"),
    A("ts_fx", "Temperature-sensor flicker pole states.", "K", "(B, S, J)", "state", "sensors: sensing.physics_temperature_sensor_tick_row",
      "P.ts_fl P.ts_key"),
    A("ts_fc", "Temperature-sensor flicker pole coefficients in use.", "1", "(B, S, J)", "state",
      "sensors: sensing.physics_temperature_sensor_tick_row", "P.ts_fl"),
    A("ts_primed", "1 when the temperature sensor's flicker state was initialized.", "flag", "(B, S)", "state",
      "sensors: sensing.physics_temperature_sensor_tick_row", ""),
    A("ts_fv", "Temperature-sensor FIFO: queued codes.", "code", "(B, S, D)", "state",
      "sensors: sensing.physics_temperature_sensor_tick_row", "S.ts_in S.ts_st S.ts_fx P.ts_tp P.ts_cmax P.ts_key P.ts_period"),
    A("ts_fr", "Temperature-sensor FIFO: release tick of each code.", "tick", "(B, S, D)", "state",
      "sensors: sensing.physics_temperature_sensor_tick_row", "P.ts_period P.ts_lat"),
    A("ts_fm", "Temperature-sensor FIFO: [head, count].", "index", "(B, S, 2)", "state",
      "sensors: sensing.physics_temperature_sensor_tick_row, sensing.io_release_temperature_row", "P.ts_period"),
    A("ts_latest", "Latest released temperature-sensor code (held; channel temp.<name>).", "code", "(B, S)",
      "ctrl_io", "edge: sensing.io_release_temperature_row", "S.ts_fv S.ts_fr S.ts_fm"),
    A("ts_new", "True when a temperature-sensor code was released at the edge.", "flag", "(B, S)", "ctrl_io",
      "edge: sensing.io_release_temperature_row", "S.ts_fr S.ts_fm"),
    A("ts_sampled", "Temperature-sensor sample result of the tick: 0 none, 1 queued, 2 lost.", "flag", "(B, S)",
      "tick", "sensors: sensing.physics_temperature_sensor_tick_row", "P.ts_period S.ts_fm"),
    A("ts_in", "True temperature at each temperature-sensor site (its thermal observer).", "K", "(B, S)", "tick",
      "sense_in: kernel._world_loop", "S.th_t_obs P.th_temp_obs", init="mrm.plant.bank.initial_state.assembly_reset_device_state: the base temperature"),
    A("ts_in_prev", "Reserved array.", "K", "(B, S)", "unused", "never:"),
    # heater readback
    A("rb_st", "Heater-readback state: [sum of V, sum of I, ticks] over the readback period.", "V, A, tick",
      "(B, N, 3)", "state", "sensors: sensing.physics_heater_readback_tick_row",
      "ring_float.he_v ring_float.he_i P.rb_period P.rb_avg"),
    A("rb_fv", "Heater-readback FIFO: queued (V, I) code pairs.", "code", "(B, N, D)", "state",
      "sensors: sensing.physics_heater_readback_tick_row", "ring_float.he_v ring_float.he_i S.rb_st P.rb_lsb_v P.rb_lsb_i P.rb_noise "
      "P.rb_cmax P.rb_avg P.rb_key P.rb_period"),
    A("rb_fr", "Heater-readback FIFO: release tick of each pair.", "tick", "(B, N, D)", "state",
      "sensors: sensing.physics_heater_readback_tick_row", "P.rb_period P.rb_lat"),
    A("rb_fm", "Heater-readback FIFO: [head, count].", "index", "(B, N, 2)", "state",
      "sensors: sensing.physics_heater_readback_tick_row, sensing.io_release_heater_readback_row", "P.rb_period"),
    # scenario
    A("sc_cache", "Cache of the scenario generators (random processes keyed by tick).", "", "(B, n_cache)", "cache",
      "scenario: generators.scen_eval_b", "P.sc_comp_i P.sc_comp_f P.sc_tab P.sc_keys"),
    A("sc_v0", "Every scenario output signal at tick k (the start of the step).", "SI", "(B, V)", "tick",
      "scenario: kernel._world_loop", "S.sc_v1", init="mrm.plant.bank.initial_state.assembly_reset_device_state: the scenario at k0"),
    A("sc_v1", "Every scenario output signal at tick k + h (the end of the step).", "SI", "(B, V)", "tick",
      "scenario: generators.scen_eval_b",
      "P.sc_comp P.sc_sig_i P.sc_sig_f P.sc_def P.sc_comp_i P.sc_comp_f P.sc_tab P.sc_keys S.sc_cache",
      init="mrm.plant.bank.initial_state.assembly_reset_device_state: the scenario at k0"),
    A("sc_va", "Scenario outputs at k + h tried by the auto policy (scratch).", "SI", "(B, V)", "tick",
      "substep: kernel._auto_substep_a", "S.sc_v1 P.sc_comp P.sc_sig_i P.sc_comp_i P.sc_comp_f P.sc_tab P.sc_keys"),
    A("sc_vp", "Scenario outputs at the start of the previous step (scenario-event detection of the auto policy).",
      "SI", "(B, V)", "state", "scenario: kernel._world_loop", "S.sc_v0"),
    # controller
    A("ctrl_p_i64", "Integer parameters of the compiled controller.", "", "(B, n)", "frozen",
      "build: plant.Plant.packing_bind_controller_buffers", ""),
    A("ctrl_p_f64", "Float parameters of the compiled controller.", "", "(B, n)", "frozen",
      "build: plant.Plant.packing_bind_controller_buffers", ""),
    A("ctrl_s_i64", "Integer state of the compiled controller.", "", "(B, n)", "ctrl_io", "edge: controller.step",
      "S.obs S.ctrl_p_i64 S.ctrl_s_i64_init", note="Also written by the fast kernel (controller.fast_kernel)."),
    A("ctrl_s_f64", "Float state of the compiled controller.", "", "(B, n)", "ctrl_io", "edge: controller.step",
      "S.obs S.ctrl_p_f64 S.ctrl_s_f64_init", note="Also written by the fast kernel (controller.fast_kernel)."),
    A("ctrl_s_i64_init", "Integer controller state after its init (restored by the controller-reset fault).", "",
      "(B, n)", "frozen", "build: plant.Plant.packing_bind_controller_buffers", ""),
    A("ctrl_s_f64_init", "Float controller state after its init (restored by the controller-reset fault).", "",
      "(B, n)", "frozen", "build: plant.Plant.packing_bind_controller_buffers", ""),
    A("act", "Held command vector act_i64 (every actuator channel), clipped to the channel ranges.", "code", "(B, A)",
      "ctrl_io", "edge: controller.step, kernel._push_act_a, io.validation_clip_actuator_codes",
      "S.obs act.tx.heater act.tx.bias act.tx.assignment act.datapath.bitstat_threshold act.monitor.pga_select "
      "act.laser.tune P.act_map ring_int.he_reg ring_int.bi_reg",
      note="A controller reset fills the heater and bias entries from the latched registers (kernel._sync_act_a).",
      init="mrm.plant.bank.initial_state.assembly_reset_device_state: the channels' init values and the initial DAC codes"),
    A("act_popped", "Command vector popped from the pipeline at its latch tick (also the round-robin save).", "code",
      "(B, A)", "tick", "latch: io.io_release_due_command_vector", "S.pipe_vals S.pipe_ticks S.pipe_meta"),
    A("obs", "Observation vector obs_i64 packed at the edge (every sensor channel and its new flag).", "code",
      "(B, n_obs)", "ctrl_io", "edge: io.packing_released_observation",
      "S.mo_samples S.mo_ticks ring_int.mo_count ring_int.mo_latest ring_bool.mo_valid ring_bool.mo_over "
      "ring_bool.mo_new S.ts_latest S.ts_new "
      "ring_int.rb_v ring_int.rb_i ring_bool.rb_new ring_int.dp_ones ring_int.dp_bits ring_int.bs_above "
      "ring_int.dp_err ring_bool.err_valid ring_int.he_reg ring_int.bi_reg "
      "P.obs_map world_int.edge_idx P.schedule"),
    A("pipe_vals", "Controller pipeline: queued command vectors (the controller latency).", "code", "(B, D, A)",
      "state", "edge: io.io_enqueue_command_vector", "S.act"),
    A("pipe_ticks", "Controller pipeline: latch tick of each queued command.", "tick", "(B, D)", "state",
      "edge: io.io_enqueue_command_vector", "P.ctrl_latency"),
    A("pipe_meta", "Controller pipeline: [head, count].", "index", "(B, 2)", "state",
      "edge: io.io_enqueue_command_vector, io.io_release_due_command_vector", "P.ctrl_latency"),
    A("sat", "Clip count of every command element (run total).", "count", "(B, A)", "counter",
      "edge: io.validation_clip_actuator_codes", "S.act P.act_map"),
    A("tune", "laser.tune register of each line.", "code", "(B, L)", "ctrl_io", "latch: io.io_latch_actuator_registers",
      "S.act_popped P.act_map", init="mrm.plant.bank.initial_state.assembly_reset_device_state: the channel's init value"),
    A("fobs", "Fast-kernel observation: [tick, N, new, code, sample tick] of the samples released now.", "code",
      "(B, 2 + 3N)", "ctrl_io", "edge: kernel._fast_tick_a", "S.mo_fv S.mo_fr S.mo_fm ring_int.fast_seen P.mo_lat"),
    A("fact", "Fast-kernel action: heater and bias code offsets (held until the next call).", "code", "(B, 2N)",
      "ctrl_io", "edge: controller.fast_kernel", "S.fobs S.ctrl_s_i64 S.ctrl_s_f64"),
    # metrics
    A("m_af", "Float metric accumulators per ring (AF_* of mrm.sim.metrics).", "", "(B, N, NAF)", "truth",
      "metrics: metrics.metrics_tick_row",
      "ring_float.det S.m_ref ring_int.order ring_bool.wrong truth.reloma ring_float.oracle ring_float.oracle_unr "
      "ring_float.he_p ring_float.p_abs ring_int.he_reg ring_bool.popped "
      "ring_float.ber ring_float.bits P.mp_f P.mp_i"),
    A("m_ai", "Integer metric accumulators per ring (AI_* of mrm.sim.metrics).", "", "(B, N, NAI)", "truth",
      "metrics: metrics.metrics_tick_row",
      "ring_float.det S.m_ref ring_int.order ring_bool.wrong ring_int.he_reg ring_bool.popped P.mp_f P.mp_i"),
    A("m_hist", "Detuning histogram per ring (ticks per bin).", "count", "(B, N, n_bins)", "truth",
      "metrics: metrics.metrics_tick_row", "ring_float.det P.mp_f P.mp_i"),
    A("m_runhist", "Histogram of excursion run lengths per ring (log2 bins).", "count", "(B, N, 48)", "truth",
      "metrics: metrics.metrics_tick_row", "ring_float.det S.m_ref P.mp_f"),
    A("m_ref", "Lock reference detuning of each ring (metrics lock_reference).", "m", "(B, N)", "truth",
      "oracle: kernel._oracle_a",
      "ring_float.oracle selfheat.dpl P.lock_ref_mode P.ph_ring S.junction ring_float.t_ring line_float.lam",
      note="Written by the oracle when lock_reference is 'oracle'; else the fixed value of MetricsState.build."),
    # oracle scratch
    A("oracle_phi", "Oracle scan: round-trip phases of the scan points (scratch).", "rad", "(B, n_pts)", "tick",
      "oracle: kernel._oracle_a", "selfheat.phi0r selfheat.phi1r selfheat.dpl P.fwhm_hz line_float.lam"),
    A("oracle_k2t", "Oracle scan: K^2 through of the scan points (scratch).", "1", "(B, n_pts)", "tick",
      "oracle: kernel._oracle_a", "selfheat.k2t"),
    A("oracle_k2d", "Oracle scan: K^2 drop of the scan points (scratch).", "1", "(B, n_pts)", "tick",
      "oracle: kernel._oracle_a", "selfheat.k2d"),
    A("oracle_amp", "Oracle scan: round-trip amplitude of the scan points (scratch).", "1", "(B, n_pts)", "tick",
      "oracle: kernel._oracle_a", "selfheat.a0 selfheat.a1"),
    A("oracle_trt", "Oracle scan: group delay of the scan points (scratch).", "s", "(B, n_pts)", "tick",
      "oracle: kernel._oracle_a", "selfheat.trt"),
    A("oracle_psi", "Oracle scan: coupler phase of the scan points (scratch).", "rad", "(B, n_pts)", "tick",
      "oracle: kernel._oracle_a", "selfheat.psi"),
    A("oracle_res0", "Oracle scan: ring response at level 0 (RING_RESPONSE_* rows; scratch).", "1", "(B, RING_RESPONSE_ROW_COUNT, n_pts)", "tick",
      "oracle: optics.physics_evaluate_ring_response_per_input_watt",
      "S.oracle_phi S.oracle_k2t S.oracle_k2d S.oracle_amp S.oracle_trt S.oracle_psi P.use_tcmt P.m_orders"),
    A("oracle_res1", "Oracle scan: ring response at level 1 (RING_RESPONSE_* rows; scratch).", "1", "(B, RING_RESPONSE_ROW_COUNT, n_pts)", "tick",
      "oracle: optics.physics_evaluate_ring_response_per_input_watt",
      "S.oracle_phi S.oracle_k2t S.oracle_k2d S.oracle_amp S.oracle_trt S.oracle_psi P.use_tcmt P.m_orders"),
    A("oracle_cw", "Oracle scan: complex workspace (scratch).", "", "(B, COMPLEX_WORKSPACE_ROW_COUNT, n_pts)", "tick",
      "oracle: optics.physics_evaluate_ring_response_per_input_watt", ""),
    A("oracle_fw", "Oracle scan: float workspace (scratch).", "", "(B, REAL_WORKSPACE_ROW_COUNT, n_pts)", "tick",
      "oracle: optics.physics_evaluate_ring_response_per_input_watt", ""),
    # truth and records
    A("truth", "Truth fields of each ring (rows: mrm.sim.metrics.TRUTH_FIELDS; listed as truth.*).", "", "(B, N_TR, N)",
      "truth", "truth: kernel._truth_a", note="Its rows are the Truth outputs (truth.*)."),
    A("truth_line", "Truth of each line: [chip input power, bus output power, wavelength].", "W, W, m", "(B, 3, L)",
      "truth", "truth: kernel._truth_a", "line_float.pchip selfheat.l_pout line_float.lam"),
    A("rec_acc", "Record accumulators of the open decimation window.", "", "(B, R, N)", "truth",
      "metrics: metrics.record_tick_row", "S.truth P.rec_i"),
    A("rec_cnt", "Ticks in the open decimation window of each record.", "count", "(B, R)", "truth",
      "metrics: metrics.record_tick_row", "P.rec_i"),
    A("rec_idx", "Samples written by each record.", "count", "(B, R)", "truth", "metrics: metrics.record_tick_row",
      "P.rec_i"),
    A("trace", "Decimated record traces: record r owns the slots rec_i[r, 3] to rec_i[r, 3] + rec_i[r, 4] - 1, one "
      "slot per completed window, one value per ring.", "", "(B, S_total, N)", "truth",
      "metrics: metrics.record_tick_row", "S.rec_acc S.rec_cnt P.rec_i"),
)
KSTATE_NAMES = tuple(a.name for a in KSTATE)


# KParams
# one kernel parameter held fixed during a run.
# `src` lists sources used when packing it.
# pp identifies PlantParams, cfg identifies config values, and unc identifies uncertainty entries.
# other prefixes point to the controller spec, plant, thermal system, metrics, scenario, or seed.
@dataclass(frozen=True)
class Param:
    name: str
    meaning: str
    unit: str
    shape: str
    src: tuple
    note: str = ""
    symbol: str = ""


# group kernel parameters in the order used by mrm.plant.bank.engine_records.assembly_engine_records and the variable map.
@dataclass(frozen=True)
class ParamGroup:
    key: str
    title: str
    params: tuple


# build a fixed kernel parameter and split its source names into a tuple.
def K(name, meaning, unit, shape, src="", note="", sym="") -> Param:
    return Param(name, meaning, unit, shape, _split(src), note, sym)


# KParams order matches the kernel tuple.
# shapes distinguish scalar, world, ring, and line values.
# B|1 permits a shared batch axis of size one.
KPARAM_GROUPS = (
    ParamGroup("sizes", "Sizes, switches and timing", (
        K("n_rings", "Number of rings N.", "count", "()", "pp.n_rings", sym=r"N"),
        K("n_lines", "Number of laser lines L.", "count", "()", "pp.n_lines"),
        K("dt", "Plant tick.", "s", "()", "pp.timing.dt_s", sym=r"\Delta t"),
        K("self_heating", "1: the implicit self-heating solve runs; 0: an explicit optics walk.", "flag", "()",
          "pp.flags.self_heating"),
        K("use_tcmt", "reserved model flag - zero for exact ring optics.", "flag", "()", "pp.flags.optics_model"),
        K("m_orders", "reserved legacy count - unused by exact ring optics.", "count", "()", "pp.optics.tcmt_orders"),
        K("period", "Controller period.", "tick", "()", "spec.period_ticks pp.timing.controller_period_ticks"),
        K("phase", "Tick of controller edge 0.", "tick", "()", "spec.phase_ticks"),
        K("jitter", "Largest controller edge jitter.", "tick", "()", "spec.tick_jitter_ticks"),
        K("key_sched", "Counter-RNG key of the edge-jitter stream.", "key", "(B,)", "seed.SCHEDULE"),
        K("ctrl_latency", "Controller latency (Controller.latency_ticks).", "tick", "()",
          "plant.controller_latency_ticks"),
        K("reset_protocol", "Reset protocol: 0 laser_ramp, 1 branch_low, 2 branch_high.", "index", "()",
          "pp.timing.reset_protocol"),
        K("ramp_ticks", "Laser turn-on ramp length of laser_ramp.", "tick", "()", "pp.timing.reset_ramp_ticks"),
        K("bias_ctrl", "1 when the controller owns tx.bias; 0 when the scenario owns it.", "flag", "()",
          "spec.bindings cfg.controller_interface.bind.tx.bias"),
        K("policy", "Substep policy: 0 fixed (1 tick), 1 auto.", "index", "()",
          "pp.timing.substep_policy plant.substep_policy"),
        K("fast_on", "1 when a compiled controller's fast kernel runs.", "flag", "()", "plant.fast_kernel"),
        K("schedule", "Controller schedule: 0 simultaneous, 1 round robin.", "index", "()",
          "spec.schedule cfg.controller_interface.schedule"),
    )),
    ParamGroup("optics", "Optics and phase model", (
        K("ph_ring", "Phase-model constants of each ring (RP_* columns of mrm.plant.phase: cold resonance, n_eff, n_g, "
          "dispersion, length, T_ref, s0, beta, T0, K^2 and their slopes, loss, loss tempcos, fill, reference bias).",
          "SI", "(B, N, NRP)", "pp.optics.lambda_res_cold_m pp.optics.n_eff pp.optics.n_g pp.optics.dn_g_dlambda_per_m "
          "pp.optics.length_m pp.optics.t_ref_k pp.thermal.dlambda_dt_s0_m_per_k pp.thermal.dlambda_dt_beta_per_k "
          "pp.thermal.dlambda_dt_t0_k pp.optics.kappa2_through pp.optics.kappa2_drop "
          "pp.optics.dln_kappa2_through_dlambda_per_m pp.optics.dln_kappa2_drop_dlambda_per_m pp.optics.alpha_i_per_m "
          "pp.optics.alpha_heat_per_m pp.optics.dln_alpha_dt_ring_per_k pp.optics.dln_alpha_dt_heater_per_k "
          "pp.junction.fill_fraction pp.optics.bias_ref_v"),
        K("jt_grid", "Reverse-bias grid of the junction tables.", "V", "(G,)",
          "electrical.JUNCTION_GRID_V_MIN electrical.JUNCTION_GRID_V_MAX",
          note="451 evenly spaced biases for the analytic depletion law."),
        K("jt_dn", "Junction table: n_eff change of the full circumference at each grid bias.", "1", "(B, G)",
          "pp.junction.eff_at_0v_m_per_v pp.junction.fill_fraction pp.junction.v_bi_v "
          "pp.junction.depletion_exponent pp.optics.lambda_res_cold_m pp.optics.n_g"),
        K("jt_al", "Junction table: free-carrier loss at each grid bias.", "1/m", "(B, G)",
          "pp.optics.alpha_fca_per_m pp.optics.bias_ref_v pp.junction.loss_ratio_q "
          "pp.junction.dqi_dv_frac_per_v pp.optics.alpha_i_per_m pp.junction.fill_fraction "
          "pp.optics.lambda_res_cold_m pp.optics.n_g pp.junction.eff_at_0v_m_per_v "
          "pp.junction.v_bi_v pp.junction.depletion_exponent"),
        K("jt_c", "Junction table: capacitance per length at each grid bias.", "F/m", "(B, G)",
          "pp.junction.capacitance_at_0v_f pp.junction.fill_fraction pp.optics.length_m "
          "pp.junction.v_bi_v pp.junction.depletion_exponent",
          note="The zero-bias capacitance is scaled by (1 + V/V_bi) raised to the depletion exponent minus one."),
        K("jt_rs", "Junction table: series resistance x length at each grid bias.", "ohm m", "(B, G)",
          "pp.junction.series_resistance_ohm pp.junction.fill_fraction pp.optics.length_m"),
        K("jt_cum", "Cumulative charge table: the integral of jt_c over the grid.", "C/m", "(B, G)",
          "pp.junction.capacitance_at_0v_f pp.junction.fill_fraction pp.optics.length_m pp.junction.v_bi_v pp.junction.depletion_exponent",
          note="kernel.cumulative_capacitance(jt_grid, jt_c)."),
        K("selfheat_int", "Integer header of the self-heating rows: sizes, offsets, flags, bus order.", "index",
          "(B, n_i)", "pp.layout.bus_order pp.flags.optics_model pp.optics.tcmt_orders"),
        K("bus_order", "Ring index at each bus position.", "index", "(N,)", "pp.layout.bus_order"),
        K("ring_to_line", "Assigned line of each ring (channel_plan.ring_to_line).", "index", "(N,)",
          "pp.layout.ring_to_line"),
        K("fwhm_hz", "Loaded linewidth of each ring.", "Hz", "(B, N)", "pp.optics.fwhm_hz",
          sym=r"\Delta f_{\mathrm{FWHM}}"),
        K("z_opt_self", "DC self-heating impedance: ring temperature rise per absorbed watt.", "K/W", "(B, N)",
          "pp.thermal.system", note="thermal.physics_self_heating_dc_gain_k_per_w(ThermalSystem).", sym=r"R_{\mathrm{th,opt}}"),
        K("dt_max_k", "|T - T_ref| that the self-heating bounds cover.", "K", "()", "plant.DEFAULT_SH_DT_MAX_K"),
        K("sh_max_iter", "Iteration limit of the self-heating solve per ring.", "count", "()", "plant.sh_max_iter",
          note="selfheat.DEFAULT_MAX_ITER."),
        K("sh_tol", "|F| tolerance of the self-heating solve.", "K", "()", "plant.sh_tol_k"),
        K("sh_n_outer", "Gauss-Seidel sweeps of the cross-ring heat at the fixed policy.", "count", "()",
          "plant.sh_n_outer", note="1, a constant of mrm.plant.bank.engine_records.assembly_engine_records."),
    )),
    ParamGroup("laser", "Laser", (
        K("las_f0", "Static frequency of each line (grid + static error).", "Hz", "(B, L)", "pp.laser.line_freq_hz",
          sym=r"f_{L,0}"),
        K("las_p0", "Nominal power of each line at the module output.", "W", "(B, L)", "pp.laser.power_w",
          sym=r"P_{L,0}"),
        K("las_frate", "Linear frequency drift.", "Hz/s", "(B, L)", "plant.LaserHw",
          note="LaserHw keyword argument; no config key (0 by default).", sym=r"\mathrm{d}f_L/\mathrm{d}t"),
        K("las_prate", "Linear relative power drift.", "1/s", "(B, L)", "plant.LaserHw",
          note="LaserHw keyword argument; no config key (0 by default)."),
        K("las_frw", "Frequency random-walk coefficient.", "Hz/s^0.5", "(B, L)", "plant.LaserHw",
          note="LaserHw keyword argument; no config key (0 by default)."),
        K("las_prw", "Relative power random-walk coefficient.", "1/s^0.5", "(B, L)", "plant.LaserHw",
          note="LaserHw keyword argument; no config key (0 by default)."),
        K("las_rho_f", "Shared variance fraction of the frequency walk per laser module.", "1", "(B,)",
          "plant.LaserHw"),
        K("las_rho_p", "Shared variance fraction of the power walk per laser module.", "1", "(B,)", "plant.LaserHw"),
        K("las_rin", "One-sided relative intensity noise of the lines.", "1/Hz", "(B,)", "pp.laser.rin_per_hz",
          sym=r"\mathrm{RIN}"),
        K("las_module", "Laser module of each line.", "index", "(L,)", "pp.laser.source_laser"),
        K("las_nmod", "Number of laser modules.", "count", "()", "pp.laser.source_laser"),
        K("las_grid_s", "Time step of the Brownian grid of the drift.", "s", "()", "plant.LaserHw"),
        K("las_depth", "Depth of the Brownian bridge of the drift.", "count", "()", "plant.LaserHw"),
        K("las_tcomp", "Scenario time compression (drift runs this much faster).", "1", "()",
          "scenario.time_compression cfg.scenario.time_compression"),
        K("las_key_drift", "Counter-RNG key of the laser drift (scenario seed).", "key", "(B,)", "seed.LASER_DRIFT"),
        K("las_key_rin", "Counter-RNG key of the laser RIN (noise seed).", "key", "(B,)", "seed.LASER_RIN"),
        K("las_tune_lsb", "Frequency step of one laser.tune code.", "Hz", "()", "cfg.laser.tune.present plant.LaserHw",
          note="pp.values['laser.tune.lsb_hz'] when present, else 0."),
        K("las_input_t", "Chip input transmission exp(-chip_input_loss): laser output to the first ring.", "1",
          "(B,)", "pp.laser.input_transmission"),
    )),
    ParamGroup("datapath", "Data path and driver", (
        K("dp_mode", "Bit pattern mode (PATTERN_* of mrm.plant.datapath).", "index", "()", "pp.flags.pattern_noise"),
        K("dp_bpt_i", "Bits per tick when it is an integer (else -1).", "count", "()",
          "pp.datapath.bitrate_hz pp.timing.dt_s"),
        K("dp_bpt_f", "Bits per tick.", "count", "()", "pp.datapath.bitrate_hz pp.timing.dt_s"),
        K("dp_words", "PRBS table: packed bit words.", "", "(n_w,)", "pp.flags.pattern_noise",
          note="datapath.cache_prbs_count_table of the PRBS order."),
        K("dp_pre", "PRBS table: prefix ones counts.", "count", "(n_w + 1,)", "pp.flags.pattern_noise"),
        K("dp_period", "PRBS period (0: no table).", "count", "()", "pp.flags.pattern_noise"),
        K("dp_key_pat", "Counter-RNG key of the bit pattern (noise seed).", "key", "(B,)", "seed.pattern"),
        K("dp_key_dp", "Counter-RNG key of the error counter and bit statistics (noise seed).", "key", "(B,)",
          "seed.datapath"),
        K("dp_link_t", "Link transmission from the TX bus output to the RX PD.", "1", "(B,)",
          "pp.datapath.link_transmission"),
        K("dp_oma_sens", "Receiver OMA sensitivity at the reference BER.", "W", "(B, N)",
          "pp.datapath.rx_sensitivity_oma_w", sym=r"\mathrm{OMA}_{\mathrm{sens}}"),
        K("dp_q_ref", "Q factor at the reference BER.", "1", "()", "pp.datapath.ber_ref"),
        K("dp_ber_floor", "Error floor of the BER.", "1", "()", "pp.datapath.ber_floor"),
        K("dp_err_period", "Error-counting period.", "tick", "()", "pp.datapath.error_count_period_ticks"),
        K("dp_err_lat", "Latency of the error count.", "tick", "(B,)", "pp.timing.error_count_latency_ticks"),
        K("dp_win_bits", "Bits in one bit-statistics window.", "count", "()", "pp.datapath.bitstat_window_bits"),
        K("dp_bs_tau", "Time constant of the bit-statistics sampler front end.", "s", "()",
          "pp.datapath.bitstat_bw_hz"),
        K("dp_bs_stia", "Noise density of the sampler front end (-1: the monitor's).", "A^2/Hz", "()",
          "pp.datapath.bitstat_noise_a_per_rt_hz"),
        K("dp_rin", "Laser RIN seen by the bit-statistics sampler.", "1/Hz", "(B,)", "pp.laser.rin_per_hz",
          sym=r"\mathrm{RIN}"),
        K("drv_swing", "Driver swing peak to peak.", "V", "(B, N)", "pp.datapath.swing_pp_v", sym=r"V_{\mathrm{pp}}"),
        K("drv_level", "Driver level convention: 0 centered, 1 one_sided.", "index", "(B,)",
          "pp.datapath.level_convention"),
        K("dp_bitrate", "Line rate.", "bit/s", "(B,)", "pp.datapath.bitrate_hz", sym=r"R_b"),
        K("drv_r_out", "Driver output resistance.", "ohm", "(B,)", "pp.datapath.driver_output_resistance_ohm",
          sym=r"R_{\mathrm{out}}"),
        K("drv_p_static", "Driver static power.", "W", "(B,)", "pp.datapath.driver_static_power_w",
          sym=r"P_{\mathrm{drv,static}}"),
        K("drv_e_tr", "Driver energy per transition.", "J", "(B,)", "pp.datapath.driver_energy_per_transition_j",
          sym=r"E_{\mathrm{tr}}"),
    )),
    ParamGroup("bias", "Bias DAC", (
        K("bi_bits", "Bias DAC bits.", "count", "()", "pp.bias_dac.bits"),
        K("bi_bit_err", "Per-bit errors of the bias DAC (zeros: the bias DAC is ideal).", "LSB", "(B, N, bits)",
          "pp.bias_dac.bits"),
        K("bi_bow", "INL bow of the bias DAC (zeros: the bias DAC is ideal).", "LSB", "(B, N)", "pp.bias_dac.bits"),
        K("bi_vmin", "Bias DAC voltage at code 0.", "V", "(B, N)", "pp.bias_dac.v_min_v", sym=r"V_{\mathrm{bias,min}}"),
        K("bi_vmax", "Bias DAC voltage at full scale.", "V", "(B, N)", "pp.bias_dac.v_max_v",
          sym=r"V_{\mathrm{bias,max}}"),
        K("bi_lat", "Bias DAC latency.", "tick", "(B,)", "pp.timing.bias_latency_ticks"),
        K("bi_min_upd", "Smallest number of ticks between two bias register writes.", "tick", "()",
          "pp.bias_dac.update_period_ticks"),
        K("bi_noise_per", "Ticks between two bias noise draws.", "tick", "()", "pp.bias_dac.update_period_ticks"),
        K("bi_noise", "Bias DAC noise rms.", "code", "(B, N)", "pp.bias_dac.noise_rms_codes"),
        K("bi_slew", "Bias DAC slew limit.", "V/s", "(B, N)", "pp.bias_dac.slew_v_per_s"),
        K("bi_settle", "Bias DAC settle time constant.", "s", "(B, N)", "pp.bias_dac.settle_tau_s"),
        K("bi_key", "Counter-RNG key of the bias DAC noise (noise seed).", "key", "(B,)", "seed.dac_bias"),
    )),
    ParamGroup("heater", "Heater DAC and driver", (
        K("he_law", "Heater driver law: 0 voltage, 1 current, 2 power.", "index", "(B,)",
          "pp.heater.driver_mode"),
        K("he_bits", "Heater DAC bits.", "count", "()", "pp.heater.dac_bits"),
        K("he_bit_err", "Per-bit errors of the heater DAC.", "LSB", "(B, N, bits)",
          "pp.heater.dac_dnl_lsb pp.heater.dac_bit_err_z pp.heater.dac_bits"),
        K("he_bow", "INL bow of the heater DAC.", "LSB", "(B, N)", "pp.heater.inl_bow_u pp.heater.dac_inl_lsb"),
        K("he_lo", "Lowest heater code (code_min).", "code", "()", "pp.heater.code_min"),
        K("he_hi", "Highest heater code (code_max).", "code", "()", "pp.heater.code_max"),
        K("he_lat", "Heater DAC latency plus the thermal transport delay.", "tick", "(B,)",
          "pp.timing.heater_latency_ticks pp.thermal.system"),
        K("he_min_upd", "Smallest number of ticks between two heater register writes.", "tick", "()",
          "pp.heater.max_update_hz"),
        K("he_slew", "Heater DAC slew limit in normalized drive.", "1/s", "(B, N)", "pp.heater.slew_codes_per_s"),
        K("he_settle", "Heater DAC settle time constant.", "s", "(B, N)", "pp.heater.settle_tau_s"),
        K("he_r0", "Cold heater resistance at the TCR reference temperature.", "ohm", "(B, N)",
          "pp.heater.r_cold_ohm", sym=r"R_{H,0}"),
        K("he_alpha", "Heater TCR.", "1/K", "(B, N)", "pp.heater.tcr_per_k", sym=r"\alpha_{\mathrm{TCR}}"),
        K("he_t0", "Reference temperature of the heater TCR.", "K", "(B, N)", "pp.heater.r_ref_temp_k", sym=r"T_{H,0}"),
        K("he_vfs", "Voltage full scale of the driver law.", "V", "(B, N)", "pp.heater.full_scale_v",
          sym=r"V_{H,\mathrm{FS}}"),
        K("he_ifs", "Current full scale of the driver law.", "A", "(B, N)", "pp.heater.full_scale_a",
          sym=r"I_{H,\mathrm{FS}}"),
        K("he_pfs", "Power full scale of the driver law.", "W", "(B, N)", "pp.heater.full_scale_w",
          sym=r"P_{H,\mathrm{FS}}"),
        K("he_vcomp", "Driver compliance voltage.", "V", "(B, N)", "pp.heater.compliance_v", sym=r"V_{\mathrm{comp}}"),
        K("he_pmax", "Heater supply power limit of the array.", "W", "(B,)", "pp.heater.supply_power_max_w",
          sym=r"P_{\mathrm{sup,max}}"),
        K("he_imax", "Heater supply current limit of the array.", "A", "(B,)", "pp.heater.supply_current_max_a",
          sym=r"I_{\mathrm{sup,max}}"),
    )),
    ParamGroup("thermal", "Thermal system", (
        K("th_a", "Lag decay factor exp(-h/tau) of every lag, per substep power of two.", "1", "(B|1, n_pow, X)",
          "pp.thermal.system", note="ThermalSystem.physics_linear_hold_coefficients(dt 2^p); Plant.solver_settled_thermal_state swaps in DC tables."),
        K("th_c0", "First-order-hold input coefficient of the start-of-step power, per lag and substep power.", "K/W",
          "(B|1, n_pow, X)", "pp.thermal.system"),
        K("th_c1", "First-order-hold input coefficient of the end-of-step power, per lag and substep power.", "K/W",
          "(B|1, n_pow, X)", "pp.thermal.system"),
        K("th_lag_src", "Source of each lag.", "index", "(X,)", "pp.thermal.system"),
        K("th_lag_obs", "Observer of each lag.", "index", "(X,)", "pp.thermal.system"),
        K("th_lag_kind", "Kind of each lag: exogenous, optical self, optical cross-ring.", "index", "(X,)",
          "pp.thermal.system"),
        K("th_opt_lags", "Indices of the optical lags.", "index", "(n_opt,)", "pp.thermal.system"),
        K("th_obs_ptr", "Start of each observer's lags (CSR pointer).", "index", "(O + 1,)", "pp.thermal.system"),
        K("th_src_ring", "Ring of each optical source (-1 other).", "index", "(Q,)", "pp.thermal.system"),
        K("th_ring_obs", "Ring observer of each ring.", "index", "(N,)", "pp.thermal.system"),
        K("th_heater_obs", "Heater-resistor observer of each ring.", "index", "(N,)", "pp.thermal.system"),
        K("th_heater_src", "Heater source of each ring.", "index", "(N,)", "pp.thermal.system"),
        K("th_wg_src", "Waveguide (absorbed light) source of each ring (-1 none).", "index", "(N,)",
          "pp.thermal.system"),
        K("th_junction_src", "Junction source of each ring (-1 none).", "index", "(N,)", "pp.thermal.system"),
        K("th_driver_src", "Driver source of each ring (-1 none).", "index", "(N,)", "pp.thermal.system"),
        K("th_agg_src", "Source of each aggressor site.", "index", "(n_agg,)", "pp.thermal.system"),
        K("th_pd_obs", "Monitor PD observer of each ring (-1 none).", "index", "(N,)", "pp.thermal.system"),
        K("th_temp_obs", "Observer of each temperature sensor.", "index", "(S,)", "pp.thermal.system"),
        K("th_src_scale", "Simulation multiplier for each heat source’s temperature rise per watt.", "1", "(Q,)", "plant.th_src_scale",
          note="Fixed at 1 in normal runs. Vary a source’s multiplier to test robustness to thermal gain uncertainty."),
    )),
    ParamGroup("monitor", "Monitor PD, AFE and ADC", (
        K("mo_pr", "Monitor values of each ring (PR_*: responsivity, background, baseline, gain error, offset, INL "
          "bow, converter).", "SI", "(B, N, NPR)", "pp.monitor.responsivity_a_per_w pp.monitor.background_fraction "
          "pp.monitor.baseline_a pp.monitor.adc_gain_error_frac pp.monitor.adc_offset_codes pp.monitor.adc_inl_lsb "
          "pp.monitor.channels_per_adc"),
        K("mo_pw", "Monitor values of each world (PW_*: gain scale, dark current law, TIA noise, LSB, reference "
          "tempco, DNL, AFE filter, tick).", "SI", "(B, NPW)",
          "pp.monitor.gain_scale pp.monitor.dark_i0_a pp.monitor.dark_t0_k pp.monitor.dark_activation_j "
          "pp.monitor.input_noise_a_per_rt_hz pp.monitor.adc_full_scale_a pp.monitor.adc_bits "
          "pp.monitor.adc_ref_tempco_per_k pp.monitor.adc_dnl_lsb pp.monitor.afe_tau_s pp.timing.dt_s"),
        K("mo_lat", "Monitor ADC latency.", "tick", "(B,)", "pp.timing.monitor_latency_ticks"),
        K("mo_phase", "Sample phase of each ring (ADC multiplexing).", "tick", "(N,)",
          "pp.monitor.channels_per_adc pp.monitor.mux_order pp.timing.adc_period_ticks"),
        K("mo_pga", "PGA gains (empty: gain 1).", "1", "(G,)", "pp.monitor.pga_gains"),
        K("mo_fl", "Flicker-noise pole coefficients of the monitor.", "", "(B, J, 10)",
          "pp.monitor.flicker_corner_hz pp.monitor.input_noise_a_per_rt_hz pp.monitor.flicker_band_min_hz"),
        K("mo_afe", "AFE type: 0 rc, 1 integrate_dump.", "index", "()", "pp.monitor.afe_type"),
        K("mo_win", "Integration window.", "tick", "()", "pp.monitor.integration_window_ticks"),
        K("mo_period", "ADC sample period.", "tick", "()", "pp.monitor.adc_period_ticks"),
        K("mo_cmax", "Largest ADC code 2^bits - 1.", "code", "()", "pp.monitor.adc_bits"),
        K("mo_shot", "1: shot noise on.", "flag", "()", "pp.flags.shot_noise"),
        K("mo_stuck", "1: a stuck converter clears monitor_valid.", "flag", "()", "pp.monitor.stuck_flagged"),
        K("mo_slot", "Counter-RNG slot offset of the monitor bank.", "index", "()", "plant.MonitorHw"),
        K("mo_key_adc", "Counter-RNG key of the TIA and flicker noise (noise seed).", "key", "(B,)",
          "seed.adc_monitor"),
        K("mo_key_shot", "Counter-RNG key of the shot noise (noise seed).", "key", "(B,)", "seed.shot_noise"),
        K("mo_key_dnl", "Counter-RNG key of the DNL thresholds (device seed).", "key", "(B,)", "seed.device"),
        K("mo_adc_site", "ADC reference site: package base or monitor PD.", "index", "()", "pp.monitor.adc_ref_site"),
    )),
    ParamGroup("temp", "Temperature sensors", (
        K("ts_tp", "Temperature-sensor values (TP_*: noise, resolution, offset, gain error, self-heating, code zero, "
          "gain pivot).", "K", "(B, S, NTP)", "pp.temp_sensors.noise_rms_k pp.temp_sensors.resolution_k "
          "pp.temp_sensors.offset_k pp.temp_sensors.gain_error_frac pp.temp_sensors.self_heating_k "
          "pp.temp_sensors.code_zero_k"),
        K("ts_period", "Sample period of each sensor.", "tick", "(S,)", "pp.temp_sensors.sample_period_ticks"),
        K("ts_lat", "Latency of each sensor.", "tick", "(B, S)", "pp.temp_sensors.latency_ticks"),
        K("ts_cmax", "Largest code of each sensor.", "code", "(S,)", "pp.temp_sensors.adc_bits"),
        K("ts_fl", "Flicker-noise pole coefficients of the sensors.", "", "(B, S, J, 10)",
          "pp.temp_sensors.flicker_corner_hz pp.temp_sensors.noise_rms_k"),
        K("ts_key", "Counter-RNG key of the sensor noise (noise seed).", "key", "(B,)", "seed.adc_temp"),
    )),
    ParamGroup("readback", "Heater readback", (
        K("rb_on", "1: the heater V/I readback exists.", "flag", "()", "pp.heater.readback_present"),
        K("rb_lsb_v", "Voltage LSB of the readback.", "V", "(B,)",
          "pp.heater.readback_v_full_scale_v pp.heater.readback_adc_bits"),
        K("rb_lsb_i", "Current LSB of the readback.", "A", "(B,)",
          "pp.heater.readback_i_full_scale_a pp.heater.readback_adc_bits"),
        K("rb_noise", "Readback noise rms.", "code", "(B,)", "pp.heater.readback_noise_rms_codes"),
        K("rb_period", "Readback sample period.", "tick", "()", "pp.timing.readback_period_ticks"),
        K("rb_lat", "Readback latency.", "tick", "(B,)", "pp.timing.readback_latency_ticks"),
        K("rb_cmax", "Largest readback code.", "code", "()", "pp.heater.readback_adc_bits"),
        K("rb_avg", "1: boxcar mean over the period; 0: track and hold.", "flag", "()", "pp.heater.readback_average"),
        K("rb_key", "Counter-RNG key of the readback noise (noise seed).", "key", "(B,)", "seed.adc_readback"),
    )),
    ParamGroup("scenario", "Scenario (compiled)", (
        K("sc_comp", "Scenario time compression.", "1", "()", "scenario.compression"),
        K("sc_sig_i", "Integer table of the scenario signals (offset, width, components).", "index", "(n_sig, 5)",
          "scenario.sig_i64"),
        K("sc_sig_f", "Float table of the scenario signals.", "", "(n_sig, 2)", "scenario.sig_f64"),
        K("sc_def", "Default value of every scenario output (also the configured scenario.ambient_c, scenario.bias_v).",
          "SI", "(V,)", "scenario.elem_default cfg.scenario.ambient_c cfg.scenario.bias_v"),
        K("sc_comp_i", "Integer table of the scenario components.", "index", "(n_comp, 11)", "scenario.comp_i64"),
        K("sc_comp_f", "Float table of the scenario components (per world when calibrated).", "", "(B|1, n_comp, 15)",
          "scenario.comp_f64"),
        K("sc_tab", "Sample tables of the scenario components.", "", "(B|1, n_tab)", "scenario.tab_f64"),
        K("sc_keys", "Counter-RNG keys of the scenario components (scenario seed).", "key", "(B, n_comp)",
          "scenario.keys"),
    )),
    ParamGroup("abi", "Controller ABI", (
        K("obs_map", "Layout of obs_i64: the source, offsets and sizes of every sensor channel.", "index",
          "(n_ch, 6)", "spec.layout"),
        K("act_map", "Layout of act_i64: destination, offset, size and range of every actuator channel.", "index",
          "(n_ch, 6)", "spec.layout"),
    )),
    ParamGroup("metrics", "Metrics, oracle and records", (
        K("mp_f",
          "Float metric settings (MP_*: dt, lock threshold, hysteresis, BER limit, histogram, time-above thresholds).",
          "SI", "(NMP_F,)", "metrics.lock_threshold_pm cfg.metrics.lock_threshold_pm cfg.metrics.hysteresis_pm "
          "cfg.metrics.ber_sample_period_s"),
        K("mp_i", "Integer metric settings (MPI_*: histogram, BER window, code range).", "index", "(NMP_I,)",
          "metrics.histogram cfg.metrics.ber_sample_period_s pp.heater.code_min pp.heater.code_max"),
        K("assign_mode", "Wrong-line rule: 0 exact assignment, 1 barrel shift allowed.", "index", "()",
          "cfg.metrics.allowed_assignments"),
        K("wrong_window", "Wrong-line window in linewidths.", "1", "()", "metrics.wrong_line_window_fwhm"),
        K("oracle_period", "Ticks between two oracle evaluations.", "tick", "()", "metrics.oracle_period_ticks"),
        K("oracle_on", "1: the oracle runs.", "flag", "()", "plant.oracle metrics.oracle"),
        K("rec_i", "Record table: Truth row, decimation, reducer, offset, samples of each record.", "index", "(R, 5)",
          "plant.record"),
        K("lock_ref_mode", "Lock reference: 0 line, 1 oracle, 2 target.", "index", "()", "metrics.lock_reference"),
    )),
    ParamGroup("auto", "Auto substep policy", (
        K("au_max_pow", "log2 of the largest auto substep.", "count", "()", "plant.auto_max_ticks"),
        K("au_max_det", "Largest resonance change per substep (sim.max_detuning_step_pm).", "m", "()",
          "pp.timing.max_detuning_step_m"),
        K("au_pabs_tol", "Largest relative change of P_abs over a substep.", "1", "()", "plant.au_pabs_tol",
          note="0.01, a constant of mrm.plant.bank.engine_records.assembly_engine_records."),
        K("au_n_outer", "Gauss-Seidel sweeps in a multi-tick substep.", "count", "()", "plant.au_n_outer",
          note="2 at the auto policy, else 1."),
    )),
)
KPARAMS = tuple(p for g in KPARAM_GROUPS for p in g.params)
KPARAMS_NAMES = tuple(p.name for p in KPARAMS)


# outputs
# What each Truth field (mrm.sim.metrics.TRUTH_FIELDS - meanings in the comments there) is computed from (kernel._truth_a, the oracle for oracle_reloma).
TRUTH_SOURCES = {
    "t_ring_k": "ring_float.t_ring", "t_heater_k": "ring_float.t_heater", "t_pd_k": "ring_float.t_pd",
    "p_heater_w": "ring_float.he_p", "p_abs_w": "selfheat.r_abs_sum", "lam_res_m": "line_float.lam ring_float.det",
    "detuning_m": "ring_float.det", "detuning_hwhm": "ring_float.det line_float.lam P.fwhm_hz",
    "p_drop_w": "selfheat.r_drop_sum",
    "i_monitor_a": "selfheat.r_drop_sum ring_float.p_bg ring_float.i_dark P.mo_pw P.mo_pr",
    "p_in_w": "selfheat.rl_pin ring_int.decl", "oma_w": "ring_float.oma",
    "reloma": "selfheat.rl_thru1 selfheat.rl_thru0 selfheat.rl_pin ring_int.decl",
    "er_db": "selfheat.rl_thru1 selfheat.rl_thru0 ring_int.decl",
    "il_db": "selfheat.rl_thru1 selfheat.rl_thru0 selfheat.rl_pin ring_int.decl", "heater_code": "ring_int.he_reg",
    "bias_v": "ring_float.bi_vavg", "order": "ring_int.order", "line_on": "ring_int.line_on",
    "t_base_k": "world_float.t_base1", "monitor_code": "ring_int.mo_latest", "oracle_reloma": "ring_float.oracle",
    "ber": "ring_float.ber", "declared_line": "ring_int.decl",
}

# What each sensor channel of mrm.core.channels.V1_CHANNEL_TABLE is packed from (io.packing_released_observation).
# `temp.{t}` stands for every temperature-sensor channel.
OBS_SOURCES = {
    "tx.monitor.samples": "S.mo_samples ring_bool.mo_new", "tx.monitor.sample_ticks": "S.mo_ticks ring_bool.mo_new",
    "tx.monitor.count": "ring_int.mo_count", "tx.monitor.latest": "ring_int.mo_latest ring_bool.mo_new",
    "temp.{t}": "S.ts_latest S.ts_new", "heater.readback_v": "ring_int.rb_v ring_bool.rb_new",
    "heater.readback_i": "ring_int.rb_i ring_bool.rb_new", "tx.ones_count": "ring_int.dp_ones",
    "tx.bits": "ring_int.dp_bits", "datapath.bitstat_above": "ring_int.bs_above",
    "rx.error_count": "ring_int.dp_err ring_bool.err_valid", "rx.error_count_valid": "ring_bool.err_valid",
    "monitor_valid": "ring_bool.mo_valid", "adc_overrange": "ring_bool.mo_over", "tx.heater.applied": "ring_int.he_reg",
    "tx.bias.applied": "ring_int.bi_reg",
}

# the registers each actuator channel reaches after the controller pipeline (io.io_latch_actuator_registers).
ACT_TARGETS = {
    "tx.heater": "ring_int.he_cmd ring_bool.val_h", "tx.bias": "ring_int.bi_cmd ring_bool.val_b",
    "tx.assignment": "ring_int.assign", "datapath.bitstat_threshold": "ring_int.bs_thr",
    "monitor.pga_select": "ring_int.pga", "laser.tune": "S.tune",
}

# LaTeX symbols of the outputs (the variable map renders them - the notation of mrm.params.symbols).
# a Truth field carries the symbol of the kernel value it is computed from.
# the command channels and most observation channels are integer codes, flags and counts - they have no symbol.
TRUTH_SYMBOLS = {
    "t_ring_k": r"T_{\mathrm{ring}}", "t_heater_k": r"T_H", "t_pd_k": r"T_{\mathrm{PD}}",
    "t_base_k": r"T_{\mathrm{base}}", "p_heater_w": r"P_H", "p_abs_w": r"P_{\mathrm{abs}}",
    "p_drop_w": r"P_{\mathrm{drop}}", "p_in_w": r"P_{\mathrm{in}}",
    "lam_res_m": r"\lambda_r", "detuning_m": r"\lambda_r - \lambda_L",
    "detuning_hwhm": r"2(\lambda_r - \lambda_L)/\Delta\lambda_{\mathrm{FWHM}}", "i_monitor_a": r"I_{\mathrm{mon}}",
    "oma_w": r"\mathrm{OMA}", "reloma": r"\mathrm{relOMA}", "er_db": r"\mathrm{ER}", "il_db": r"\mathrm{IL}",
    "bias_v": r"V_{\mathrm{bias}}", "order": r"m", "ber": r"\mathrm{BER}",
}
OBS_SYMBOLS = {"rx.error_count": r"N_{\mathrm{err}}", "tx.bits": r"N_{\mathrm{bits}}"}
ACT_SYMBOLS: dict = {}
# summary metrics (mrm.sim.metrics.summarize) - a bar is the time average over the run
METRIC_SYMBOLS = {
    "mean_p_abs_w": r"\overline{P_{\mathrm{abs}}}", "mean_detuning_pm": r"\overline{\lambda_r - \lambda_L}",
    "rms_detuning_pm": r"\mathrm{rms}(\lambda_r - \lambda_L)",
    "max_abs_detuning_pm": r"\max\lvert\lambda_r - \lambda_L\rvert", "heater_energy_j": r"E_H",
    "max_window_ber": r"\max\mathrm{BER}_{\mathrm{win}}",
}


# layout helpers
# return integer row indices and row counts for all state blocks.
# the kernel exposes these as module constants so compiled code can address rows directly.
# reject duplicate constant names.
def index_constants() -> dict:
    out = {}
    for block in BLOCKS:
        for i, field_info in enumerate(block.fields):
            constant_name = block.const(field_info)
            if constant_name in out:
                raise ValueError(f"state_spec: index constant {constant_name} defined twice")
            out[constant_name] = i
        out[block.count] = len(block.fields)
    return out


# return a 62-bit compatibility signature for the ordered compiled layout.
# combine CRC32 and Adler32 over block row names and KParams/KState field names.
# the kernel embeds this signature in cached code and checks it before use.
def layout_signature() -> int:
    import zlib
    text = "|".join([";".join(b.key + ":" + ",".join(b.names) for b in BLOCKS), ",".join(KPARAMS_NAMES),
                     ",".join(KSTATE_NAMES)])
    crc = zlib.crc32(text.encode())
    checksum = zlib.adler32(text.encode())
    return ((crc << 30) ^ checksum) & ((1 << 62) - 1)
