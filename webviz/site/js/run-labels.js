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
  tlc_monitor_heater_cycle: "Heating beside the photodiode",
  tlc_hotspot_and_fade: "Local heating and optical loss",
  monitor_heater_cycle: "Heating beside the photodiode",
  nearby_heater_cycle: "Nearby heater cycle",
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
// Older recordings keep their original experiment identifiers on disk.
const historicalNames = {
  "a1_slide10_aggressor_pd_adjacent": "monitor_heater_cycle",
  "a2_808_aggressor_pd_adjacent": "monitor_heater_ramp",
  "a1_slide10_aggressor": "nearby_heater_cycle",
  "a2_808_aggressor": "periodic_heater_ramp",
  "tlc_a1_pd_adjacent": "tlc_monitor_heater_cycle",
  "tlc_a1": "tlc_nearby_heater_cycle",
  "a1_pd_adjacent_tlc": "monitor_heater_cycle_tlc",
  "a1_pd_adjacent": "monitor_heater_cycle",
  "a2_pd_adjacent": "monitor_heater_ramp",
  "a1_pi_lock": "nearby_heater_cycle_pi_lock",
  "a1_tlc": "nearby_heater_cycle_tlc",
  "a1_g26_calibrated": "nearby_heater_g26_calibrated",
  "a3_laser_sweep": "laser_wavelength_sweep",
  "a4_soak": "thermal_soak",
  "a6_connector_remate": "connector_remate",
  "a7_reloma_plane": "optical_contrast_map",
  "b1_squelch": "drive_interruption",
  "b2_laser_failover": "laser_failover",
  "b3_xpu_power_step": "processor_power_step",
  "b5_cold_start": "cold_start",
  "a1-slide10-aggressor-pd-adjacent": "monitor-heater-cycle",
  "a2-808-aggressor-pd-adjacent": "monitor-heater-ramp",
  "a1-slide10-aggressor": "nearby-heater-cycle",
  "a2-808-aggressor": "periodic-heater-ramp",
  "tlc-a1-pd-adjacent": "tlc-monitor-heater-cycle",
  "tlc-a1": "tlc-nearby-heater-cycle",
  "a1-pd-adjacent-tlc": "monitor-heater-cycle-tlc",
  "a1-pd-adjacent": "monitor-heater-cycle",
  "a2-pd-adjacent": "monitor-heater-ramp",
  "a1-pi-lock": "nearby-heater-cycle-pi-lock",
  "a1-tlc": "nearby-heater-cycle-tlc",
  "a1-g26-calibrated": "nearby-heater-g26-calibrated",
  "a3-laser-sweep": "laser-wavelength-sweep",
  "a4-soak": "thermal-soak",
  "a6-connector-remate": "connector-remate",
  "a7-reloma-plane": "optical-contrast-map",
  "b1-squelch": "drive-interruption",
  "b2-laser-failover": "laser-failover",
  "b3-xpu-power-step": "processor-power-step",
  "b5-cold-start": "cold-start",
  "a1": "nearby_heater_cycle",
  "a2": "periodic_heater_ramp",
  "a3": "laser_sweep_emulation",
  "a4": "soak",
  "a6": "connector_remate",
  "a7": "reloma_plane",
  "b1": "squelch",
  "b2": "laser_failover",
  "b3": "xpu_power_step",
  "b5": "cold_start",
  "a1_aggressor": "nearby_heater_cycle"
};

export function experimentText(text) {
  if (!text) return text;
  const descriptions = {
    "A1 aggressor, one period; TLC matrix": "Nearby heater cycle",
    "A1 at the PD-adjacent site, one period; TLC matrix": "Heater cycle beside the monitor photodiode",
  };
  if (descriptions[text]) return descriptions[text];
  return text.replace(/A1(?: slide-10)? aggressor|[AB][1-7]\b/gi, (word, offset) => {
    const words = {"a1": "nearby heater cycle", "a2": "periodic heater ramp", "a3": "laser wavelength sweep", "a4": "thermal soak", "a6": "connector remate", "a7": "optical contrast map", "b1": "drive interruption", "b2": "laser failover", "b3": "processor power step", "b5": "cold start"};
    const name = words[word.toLowerCase().slice(0, 2)];
    return name ? (offset ? name : name[0].toUpperCase() + name.slice(1)) : word;
  });
}
export function experimentFile(filename) {
  return filename?.replace(/[^/]+(?=\.yaml$)/, stem => historicalNames[stem] || stem);
}

export function label(s) {
  if (s == null || s === "") return "Not recorded";
  s = historicalNames[s] || (String(s).startsWith('acc_') ? (historicalNames[String(s).slice(4)] || String(s).slice(4)) : s);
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
  tlc_nearby_heater_cycle: "Nearby heater cycle",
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
  acc_optical_contrast_map: "Optical contrast across temperature and bias",
  swing_pulse: "Drive-swing interruption",
  swing_pulse_mc: "Drive-swing interruption across banks",
  swing_pulse_sweep: "Drive-swing parameter sweep",
  tlc_power_step: "3 dB power drop",
  tlc_monitor_heater_cycle: "Heating beside the photodiode",
});

export function deviceLabel(preset) {
  const identifier = String(preset ?? '').toLowerCase();
  const devices = {
    g26: 'lightmatter_2026_eight_ring_transmitter',
    g25_test_vehicle: 'lightmatter_2025_single_ring_test_device',
    g25_test_vehicle_calibrated: 'lightmatter_2025_single_ring_test_device_calibrated',
    g26_calibrated: 'lightmatter_2026_eight_ring_transmitter_calibrated',
    g26_fast_thermal: 'lightmatter_2026_eight_ring_transmitter_fast_heat_response',
    g26_slow_thermal: 'lightmatter_2026_eight_ring_transmitter_slow_heat_response',
    g26_fsr_edge: 'lightmatter_2026_eight_ring_transmitter_resonance_spacing_1_53_thz',
    g26_fsr_window_a: 'lightmatter_2026_eight_ring_transmitter_resonance_spacing_1_47_thz',
    g26_h86: 'lightmatter_2026_eight_ring_transmitter_thermal_shift_86_pm_per_kelvin',
    g26_h86_sensor: 'lightmatter_2026_eight_ring_transmitter_sensor_reads_80_percent_of_ring_temperature_rise',
    g26_low_eta: 'lightmatter_2026_eight_ring_transmitter_low_absorption',
    g26_heater_loss: 'lightmatter_2026_eight_ring_transmitter_heater_dependent_optical_loss',
    g26_hot_selfheat: 'lightmatter_2026_eight_ring_transmitter_strong_optical_self_heating',
    g26_overcoupled: 'lightmatter_2026_eight_ring_transmitter_overcoupled',
    g26_tec_package: 'lightmatter_2026_eight_ring_transmitter_temperature_controlled_package',
    g26_textbook_thermal: 'lightmatter_2026_eight_ring_transmitter_textbook_heat_response',
    g26_undercut: 'lightmatter_2026_eight_ring_transmitter_undercut_heater',
  };
  const name = devices[identifier] ?? identifier;
  if (name.startsWith('lightmatter_')) {
    return name.replace('lightmatter_', 'Lightmatter ').replace('eight_ring', 'eight-ring')
      .replace('single_ring', 'single-ring').replaceAll('_', ' ');
  }
  return preset;
}
