# Map saved signals, sensor readings and command fields to the state that produced them.
from __future__ import annotations

# outputs
# What each Truth field (mrm.sim.metrics.TRUTH_FIELDS - meanings in the comments there) is computed from (kernel._physics_evaluate_world_truth, the oracle for oracle_reloma).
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
# summary metrics (mrm.sim.metrics.packing_run_scores) - a bar is the time average over the run
METRIC_SYMBOLS = {
    "mean_p_abs_w": r"\overline{P_{\mathrm{abs}}}", "mean_detuning_pm": r"\overline{\lambda_r - \lambda_L}",
    "rms_detuning_pm": r"\mathrm{rms}(\lambda_r - \lambda_L)",
    "max_abs_detuning_pm": r"\max\lvert\lambda_r - \lambda_L\rvert", "heater_energy_j": r"E_H",
    "max_window_ber": r"\max\mathrm{BER}_{\mathrm{win}}",
}
