const names = {
  tlc: "Original thermal locking controller",
  tlc_arm2: "Tuned thermal locking controller",
  tlc_software_strict_aligned_thermal_fade: "TLC with fade recovery",
  tlc_wdm: "Wavelength search + TLC",
  pi_lock_c: "PI lock",
  pi_lock: "PI lock",
  wdm_supervisor: "Wavelength search",
  tlc_aligned_one_db: "1 dB power drop",
  fibre_loss_step: "Shared optical loss",
  tlc_a1_pd_adjacent: "Heating beside the photodiode",
  tlc_hotspot_and_fade: "Local heating and optical loss",
  a1_slide10_aggressor_pd_adjacent: "Heating beside the photodiode",
  a1_slide10_aggressor: "Local heater cycle",
  delta_db: "Loss change (dB)",
  t_s: "Event time (s)",
  t_on_s: "Start (s)",
  t_off_s: "End (s)",
  ambient_c: "Ambient temperature (°C)",
  state: "Controller mode",
  detuning_est_pm: "Estimated detuning (pm)",
  heater_code: "Applied heater code",
  monitor_code: "Monitor ADC code",
  detuning_m: "Resonance detuning",
  reloma: "Relative optical modulation",
  i_monitor_a: "Monitor current",
  p_drop_w: "Drop-port power",
  t_ring_k: "Ring temperature",
  lam_res_m: "Resonance wavelength",
  p_in_w: "Input power",
  p_heater_w: "Heater power",
  line_on: "Nearby laser line",
  locked_final: "Locked at the end",
  wrong_line_final: "On a wrong line at the end",
  max_abs_lock_error_pm: "Peak lock error (pm)",
  excursion_max_s: "Longest loss of lock (s)",
  ber_mean: "Mean predicted BER",
  mean_reloma: "Mean relative optical modulation",
  max_window_ber: "Highest window BER",
  bits: "Bits sent",
  oracle_reloma: "Best stable relative modulation",
  oma_penalty_db: "Optical contrast lost (dB)",
  t_base_k: "Base temperature",
  cold_settled: "Cold, settled",
  locked_steady_state: "Locked steady state",
  mc: "Monte Carlo",
};
export function label(s) {
  if (s == null || s === "") return "Not recorded";
  if (names[s]) return names[s];
  const text = String(s)
    .replaceAll("_", " ")
    .replaceAll(".", " · ")
    .replace(/\b(tlc|adc|dac|ber|oma|wdm|pi|mpc|rms|ghz|fsr)\b/gi, (x) =>
      x.toUpperCase(),
    );
  return text[0].toUpperCase() + text.slice(1);
}
export function number(x) {
  if (x == null) return "Not recorded";
  if (typeof x === "boolean") return x ? "Yes" : "No";
  if (typeof x !== "number") return String(x);
  return x !== 0 && (Math.abs(x) < 0.0001 || Math.abs(x) >= 1e7)
    ? x.toExponential(2)
    : Number(x.toPrecision(5)).toLocaleString("en-US", {
        maximumSignificantDigits: 5,
      });
}
export function signal(key, dt) {
  const [raw, spec] = key.replace(/^controller\//, "").split("@");
  const scales = {
    detuning_m: [1e12, "pm"],
    detuning_target_m: [1e12, "pm"],
    lam_res_m: [1e9, "nm"],
    lam_m: [1e9, "nm"],
    p_chip_w: [1e3, "mW"],
    p_out_w: [1e3, "mW"],
    i_monitor_a: [1e6, "µA"],
    p_in_w: [1e3, "mW"],
    p_drop_w: [1e6, "µW"],
    p_heater_w: [1e3, "mW"],
    t_ring_k: [1, "K"],
    t_base_k: [1, "K"],
  };
  const [scale, unit] = scales[raw] || [1, ""];
  const [ticks, reducer] = spec?.split(":") || [];
  const window = ticks && dt ? number(1000 * dt * Number(ticks)) + " ms" : "";
  return {
    raw,
    scale,
    unit,
    title: label(raw) + (unit ? " (" + unit + ")" : ""),
    window: spec
      ? ({
          mean: "Average",
          last: "Last value",
          min: "Minimum",
          max: "Maximum",
        }[reducer] || label(reducer)) +
        " over " +
        window
      : "Controller update",
  };
}
Object.assign(names, {
  tlc_a1: "Local heating",
  tlc_cold_campaign: "Cold-start campaign",
  cold_start: "Cold start",
  static: "Steady operation",
  t_on_s: "Starts at (s)",
  t_off_s: "Ends at (s)",
  residual_swing: "Remaining electrical swing",
  rings: "Affected rings",
  mode: "Mode",
  noma: "Normal modulation",
  mean_reloma_db: "Mean optical contrast (dB)",
  max_abs_detuning_pm: "Largest absolute detuning (pm)",
  ber_windows: "Complete BER windows",
  integrated_errors: "Expected bit errors",
  peak_slew_codes_per_s: "Peak heater slew (codes/s)",
  ber_windows_over_limit: "BER windows over the limit",
  max_window_ber: "Highest BER in a complete window",
  first_lock_s: "First lock (s)",
  heater_sat_s: "Time at the heater limit (s)",
  heater_low_rail_s: "Time at minimum heater code (s)",
  time_to_lock_s: "Time to lock (s)",
  excursion_count: "Lock excursions",
  time_unlocked_s: "Time unlocked (s)",
  warm_start_no_code: "No reachable warm-start code",
  i_monitor_a: "Monitor current",
  p_abs_w: "Absorbed power (W)",
  p_chip_w: "Power entering the chip",
  p_out_w: "Bus output power",
  er_db: "Extinction ratio (dB)",
  il_db: "Insertion loss (dB)",
  bias_v: "Junction bias (V)",
  ber: "Predicted bit error rate",
  declared_line: "Assigned wavelength index",
  t_pd_k: "Photodiode temperature (K)",
  t_heater_k: "Heater temperature (K)",
  detuning_hwhm: "Detuning in half-linewidths",
  lam_m: "Laser wavelength",
  tick: "Final plant tick",
  detuning_target_m: "Target detuning",
  code_ok: "Heater can reach the target",
  reloma_db: "Best stable optical contrast (dB)",
  reloma_unrestricted_db:
    "Best optical contrast including unstable points (dB)",
  wrong_line_risk: "Wrong-line risk",
  fsr_hop_risk: "Could move to another resonance order",
  oracle_reloma_bank_db: "Best stable bank contrast (dB)",
  supply_scale: "Heater supply scale",
  supply_limited: "At the supply limit",
  "thermal.t_base_k": "Base temperature",
  "thermal.xpu_rise_k": "Temperature rise from the processor",
  "thermal.aggressor_w": "External heater power",
  "laser.dfreq_hz": "Laser frequency shift",
  "laser.power_delta_db": "Laser power change",
  "laser.line_enable": "Laser line enabled",
  "optical.input_loss_delta_db": "Shared optical input loss",
  "data.ones_density": "Fraction of ones",
  "data.transition_density": "Fraction of bits that switch",
  "data.swing_scale": "Drive swing",
  "data.driver_enable": "Data driver enabled",
  "tx.bias_v": "Junction bias",
  "tx.bias_offset_v": "Junction bias offset",
  "fault.adc_drop": "Drop monitor samples",
  "fault.adc_stuck": "Freeze the monitor reading",
  "fault.adc_saturate": "Force the monitor to full scale",
  "fault.dac_glitch_codes": "Heater code glitch",
  "fault.controller_reset": "Reset the controller",
  const: "Constant",
  pwl: "Table of values",
  oma_w: "Output modulation amplitude (W)",
  sigma_pm: "Estimated uncertainty (pm)",
  sigma: "Estimated uncertainty",
  dither_amp_pm: "Dither amplitude (pm)",
  software_scan_stage: "Recovery stage",
  dark_offset_active: "Dark-current correction active",
  software_guard: "Neighbor guard active",
  software_captured: "Recovery capture recorded",
  moderate_fade_ratio: "Estimated remaining optical power fraction",
  integrator_saturated: "Integrator at its limit",
  core_step_us: "Controller compute time (µs)",
  rate_est_pm_per_ms: "Estimated drift (pm/ms)",
});
Object.assign(names, {
  mpc_c: "Model predictive control",
  kalman_lqg_c: "Kalman–LQG",
  dither_lockin_c: "Dither lock-in",
  tlc_pi: "TLC PI",
  quasi_static: "Locked steady state",
  acc_a7_reloma_plane: "Optical contrast across temperature and bias",
  swing_pulse: "Drive-swing interruption",
  swing_pulse_mc: "Drive-swing interruption across banks",
  swing_pulse_sweep: "Drive-swing parameter sweep",
  tlc_power_step: "3 dB power drop",
  tlc_a1_pd_adjacent: "Heating beside the photodiode",
});
