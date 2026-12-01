# State shared by the rings of one world and state per incoming laser line.
from __future__ import annotations

from mrm.sim.state_layout.fields import (
    Block,
    assembly_state_row,
)

WI = Block("world_int", "Per-world integers S.world_int", "Integer values of each world (B, NWI).",
           "(B,)", "int64", "WI_", "NWI", (
    assembly_state_row("edge_next", "Tick of the next controller edge.", "tick", "state", "edge: delivery._helper_schedule_next_edge_a",
      "world_int.edge_idx P.phase P.period P.jitter P.key_sched", init="mrm.plant.bank.initial_state.assembly_reset_device_state: the first edge at or after k0"),
    assembly_state_row("edge_idx", "Index of the next controller edge, counted from the controller phase.", "index", "state",
      "edge: delivery._helper_schedule_next_edge_a", "P.period P.phase", init="mrm.plant.bank.initial_state.assembly_reset_device_state"),
    assembly_state_row("k_reset", "Tick of the last reset (start of the laser turn-on ramp).", "tick", "state",
      "reset: initial_state.assembly_reset_device_state", "", note="Only mrm.plant.bank.initial_state.assembly_reset_device_state writes it."),
    assembly_state_row("n_fail", "Self-heating solves that did not converge (run total).", "count", "counter",
      "thermal: heat_step._solver_coupled_temperatures_for_tick", "ring_float.t_new"),
    assembly_state_row("pipe_over", "Commands lost because the controller pipeline was full (run total).", "count", "counter",
      "edge: delivery._io_push_held_command_a", "S.pipe_meta"),
    assembly_state_row("mon_lost", "Monitor samples dropped at release because more than M arrived (run total).", "count", "counter",
      "edge: sensing.io_release_monitor_row", "S.mo_fm"),
    assembly_state_row("mon_fifo_lost", "Monitor samples lost to a full ADC FIFO (run total).", "count", "counter",
      "sensors: sensors.io_sample_world_sensors", "ring_int8.mo_sampled"),
    assembly_state_row("bs_new", "Reserved row.", "count", "unused", "never:"),
    assembly_state_row("oracle_next", "Tick after which the oracle runs again.", "tick", "state", "oracle: endpoint.io_record_world_endpoint",
      "P.oracle_period P.oracle_on", init="mrm.plant.bank.initial_state.assembly_reset_device_state: k0"),
    assembly_state_row("pending_edge", "Python path: the edge tick at which the kernel stopped for the Python controller (-1 none).",
      "tick", "ctrl_io", "edge: timeline._physics_advance_world_steps", "world_int.edge_next", init="mrm.plant.bank.initial_state.assembly_reset_device_state: -1"),
    assembly_state_row("ctrl_reset", "1 when a scenario controller-reset fault waits for the next controller edge.", "flag", "state",
      "scenario: inputs.io_apply_world_inputs", "S.sc_v0 world_int.ctrl_reset_prev",
      note="Served (and set to 0) at the next edge of a compiled controller."),
    assembly_state_row("ctrl_reset_prev", "Level of the controller-reset fault signal at the previous tick (rising-edge detection).",
      "flag", "state", "scenario: inputs.io_apply_world_inputs", "S.sc_v0"),
    assembly_state_row("n_substeps", "Plant steps run (run total).", "count", "counter", "bookkeeping: timeline._physics_advance_world_steps", ""),
    assembly_state_row("n_ticks", "Ticks run (run total).", "count", "counter", "bookkeeping: timeline._physics_advance_world_steps", "world_int.last_h"),
    assembly_state_row("sat_total", "Command elements clipped to their channel range (run total).", "count", "counter",
      "edge: delivery._io_push_held_command_a, io.validation_clip_actuator_codes", "S.act P.act_map"),
    assembly_state_row("temp_lost", "Temperature-sensor samples lost to a full FIFO (run total).", "count", "counter",
      "sensors: sensors.io_sample_world_sensors", "S.ts_sampled"),
    assembly_state_row("rb_lost", "Heater readback samples lost to a full FIFO (run total).", "count", "counter",
      "sensors: sensors.io_sample_world_sensors", "ring_int8.rb_sampled"),
    assembly_state_row("err_lost", "Reserved row.", "count", "unused", "never:"),
    assembly_state_row("sub_h_max", "Largest multi-tick substep of the auto policy (run maximum).", "tick", "counter",
      "bookkeeping: timeline._physics_advance_world_steps", "world_int.last_h"),
    assembly_state_row("fast_calls", "Fast-kernel calls (run total).", "count", "counter", "edge: delivery._io_deliver_fast_samples_a", "S.mo_fr"),
    assembly_state_row("sh_iter", "Ring evaluations of the self-heating solve (run total).", "count", "counter",
      "thermal: timeline._physics_advance_world_steps", "ring_int.n_iter"),
    assembly_state_row("last_h", "Length h of the previous step: 1 tick at the fixed policy; at the auto policy the largest power of "
      "two that the rules of kernel._helper_auto_substep_a allow (at most double the previous one).", "tick", "state",
      "bookkeeping: timeline._physics_advance_world_steps, step_length._helper_auto_substep_a",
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
    assembly_state_row("sat_first_tick", "Tick of the first out-of-range command element (-1 none).", "tick", "counter",
      "edge: delivery._validation_record_first_out_of_range_a", "S.act P.act_map", init="mrm.plant.bank.initial_state.assembly_reset_device_state: -1"),
    assembly_state_row("sat_first_elem", "act_i64 index of the first out-of-range command element.", "index", "counter",
      "edge: delivery._validation_record_first_out_of_range_a", "S.act P.act_map"),
    assembly_state_row("sat_first_val", "Value of the first out-of-range command element.", "code", "counter",
      "edge: delivery._validation_record_first_out_of_range_a", "S.act P.act_map"),
))

WF = Block("world_float", "Per-world floats S.world_float", "Float values of each world (B, NWF).",
           "(B,)", "float64", "WF_", "NWF", (
    assembly_state_row("t_base0", "Base temperature with the XPU rise at the reset tick.", "K", "state", "reset: initial_state.assembly_reset_device_state",
      "S.sc_v0", note="Only mrm.plant.bank.initial_state.assembly_reset_device_state writes it; the reference engine (kernel_ref) reads it."),
    assembly_state_row("t_base1", "Base temperature with the XPU rise at the end of the step (signals thermal.t_base_k + "
      "thermal.xpu_rise_k).", "K", "tick", "substep: timeline._physics_advance_world_steps", "S.sc_v1",
      init="mrm.plant.bank.initial_state.assembly_reset_device_state: the value at k0", sym=r"T_{\mathrm{base}}"),
    assembly_state_row("he_scale", "Supply-limit scale factor of the heater drives (1 below the limit).", "1", "tick",
      "heater: electrical.physics_apply_supply_limits", "ring_float.he_p ring_float.he_i P.he_pmax P.he_imax",
      note="Written, not read by the kernel."),
    assembly_state_row("rate_m_per_tick", "Largest resonance change per tick in the previous step (auto policy).", "m/tick", "state",
      "bookkeeping: timeline._physics_advance_world_steps", "truth.lam_res_m ring_float.lamres_prev", const="WF_RATE"),
    assembly_state_row("bi_scale", "Reserved row.", "1", "unused", "never:"),
    assembly_state_row("ramp", "Laser turn-on ramp factor of the laser_ramp reset protocol (0 to 1).", "1", "tick",
      "laser: inputs.io_apply_world_inputs", "world_int.k_reset P.ramp_ticks P.reset_protocol"),
    assembly_state_row("loss_key", "Scenario input-loss value whose factor is in world_float.loss_val (cache key).", "dB", "cache",
      "laser: inputs.io_apply_world_inputs", "S.sc_v0", init="mrm.plant.bank.initial_state.assembly_reset_device_state: nan (no key)"),
    assembly_state_row("loss_val", "Linear chip-input loss factor of the scenario, 10^(-dB/10).", "1", "tick",
      "laser: inputs.io_apply_world_inputs", "S.sc_v0", note="Computed again only when the scenario value changes."),
))

LF = Block("line_float", "Per-line floats S.line_float", "Float values of each laser line (B, NLF, L).",
           "(B, L)", "float64", "LF_", "NLF", (
    assembly_state_row("f", "Line frequency in this tick (static error, drift, random walk, scenario step and laser.tune).", "Hz",
      "tick", "laser: laser.physics_emit_laser_lines_for_world",
      "P.las_f0 P.las_frate P.las_frw P.las_rho_f P.las_module P.las_nmod P.las_grid_s P.las_depth P.las_tcomp "
      "P.las_key_drift P.dt line_float.df line_float.tune_hz S.las_cache_j S.las_wlo S.las_whi", sym=r"f_L"),
    assembly_state_row("p", "Line power at the laser-module output in this tick (drift, random walk, RIN, scenario scale).", "W", "tick",
      "laser: laser.physics_emit_laser_lines_for_world", "P.las_p0 P.las_prate P.las_prw P.las_rho_p P.las_rin P.las_module P.las_nmod "
      "P.las_grid_s P.las_depth P.las_tcomp P.las_key_drift P.las_key_rin P.dt line_float.ps line_float.en_b "
      "S.las_cache_j S.las_wlo S.las_whi", sym=r"P_L"),
    assembly_state_row("pchip", "Line power at the chip input: module power x input transmission x scenario loss x ramp.", "W", "tick",
      "laser: inputs.io_apply_world_inputs", "line_float.p P.las_input_t world_float.loss_val world_float.ramp",
      sym=r"P_{L,\mathrm{chip}}"),
    assembly_state_row("lam", "Line wavelength c / f.", "m", "tick", "laser: inputs.io_apply_world_inputs", "line_float.f", sym=r"\lambda_L"),
    assembly_state_row("en", "Reserved row.", "1", "unused", "never:"),
    assembly_state_row("df", "Frequency offset of the line from the scenario (signal laser.dfreq_hz).", "Hz", "tick",
      "laser: inputs.io_apply_world_inputs", "S.sc_v0"),
    assembly_state_row("ps", "Power scale of the line: the scenario power step x the clipped enable factor.", "1", "tick",
      "laser: inputs.io_apply_world_inputs", "line_float.pdb_pow S.sc_v0"),
    assembly_state_row("tune_hz", "laser.tune frequency offset of the line.", "Hz", "tick", "laser: inputs.io_apply_world_inputs",
      "S.tune P.las_tune_lsb"),
    assembly_state_row("en_b", "1 when the line is on (scenario enable factor above 0).", "flag", "tick", "laser: inputs.io_apply_world_inputs",
      "S.sc_v0"),
    assembly_state_row("pdb_key", "Scenario power step (dB) whose factor is in line_float.pdb_pow (cache key).", "dB", "cache",
      "laser: inputs.io_apply_world_inputs", "S.sc_v0", init="mrm.plant.bank.initial_state.assembly_reset_device_state: nan (no key)"),
    assembly_state_row("pdb_pow", "Linear factor 10^(dB/10) of the scenario power step.", "1", "cache", "laser: inputs.io_apply_world_inputs",
      "line_float.pdb_key"),
))
