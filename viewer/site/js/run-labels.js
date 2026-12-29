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
  wrong_line_rings: "Rings on a wrong laser line",
  fsr_hop_events: "Jumps to another resonance order",
  monitor_error_pct: "Monitor reading error (%)",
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
  "a1_lightmatter_2026_eight_ring_transmitter_calibrated": "nearby_heater_lightmatter_2026_eight_ring_transmitter_calibrated",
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
  "a1-lightmatter_2026_eight_ring_transmitter-calibrated": "nearby-heater-lightmatter_2026_eight_ring_transmitter-calibrated",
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
    lightmatter_2026_eight_ring_transmitter: 'lightmatter_2026_eight_ring_transmitter',
    lightmatter_2025_single_ring_test_device: 'lightmatter_2025_single_ring_test_device',
    lightmatter_2025_single_ring_test_device_calibrated: 'lightmatter_2025_single_ring_test_device_calibrated',
    lightmatter_2026_eight_ring_transmitter_calibrated: 'lightmatter_2026_eight_ring_transmitter_calibrated',
    lightmatter_2026_eight_ring_transmitter_fast_heat_response: 'lightmatter_2026_eight_ring_transmitter_fast_heat_response',
    lightmatter_2026_eight_ring_transmitter_slow_heat_response: 'lightmatter_2026_eight_ring_transmitter_slow_heat_response',
    lightmatter_2026_eight_ring_transmitter_resonance_spacing_1_53_thz: 'lightmatter_2026_eight_ring_transmitter_resonance_spacing_1_53_thz',
    lightmatter_2026_eight_ring_transmitter_resonance_spacing_1_47_thz: 'lightmatter_2026_eight_ring_transmitter_resonance_spacing_1_47_thz',
    lightmatter_2026_eight_ring_transmitter_thermal_shift_86_pm_per_kelvin: 'lightmatter_2026_eight_ring_transmitter_thermal_shift_86_pm_per_kelvin',
    lightmatter_2026_eight_ring_transmitter_sensor_reads_80_percent_of_ring_temperature_rise: 'lightmatter_2026_eight_ring_transmitter_sensor_reads_80_percent_of_ring_temperature_rise',
    lightmatter_2026_eight_ring_transmitter_low_absorption: 'lightmatter_2026_eight_ring_transmitter_low_absorption',
    lightmatter_2026_eight_ring_transmitter_heater_dependent_optical_loss: 'lightmatter_2026_eight_ring_transmitter_heater_dependent_optical_loss',
    lightmatter_2026_eight_ring_transmitter_strong_optical_self_heating: 'lightmatter_2026_eight_ring_transmitter_strong_optical_self_heating',
    lightmatter_2026_eight_ring_transmitter_overcoupled: 'lightmatter_2026_eight_ring_transmitter_overcoupled',
    lightmatter_2026_eight_ring_transmitter_temperature_controlled_package: 'lightmatter_2026_eight_ring_transmitter_temperature_controlled_package',
    lightmatter_2026_eight_ring_transmitter_textbook_heat_response: 'lightmatter_2026_eight_ring_transmitter_textbook_heat_response',
    lightmatter_2026_eight_ring_transmitter_undercut_heater: 'lightmatter_2026_eight_ring_transmitter_undercut_heater',
  };
  const name = devices[identifier] ?? identifier;
  if (name.startsWith('lightmatter_')) {
    return name.replace('lightmatter_', 'Lightmatter ').replace('eight_ring', 'eight-ring')
      .replace('single_ring', 'single-ring').replaceAll('_', ' ');
  }
  return preset;
}

// Plain-English names. Each controller reads a ring's monitor photodiode and sets its heater.
Object.assign(names, {
  tlc: 'Thermal lock controller (original)',
  tlc_arm2: 'Thermal lock controller (tuned for this transmitter)',
  tlc_software_strict_aligned_thermal_fade: 'Thermal lock controller with fade recovery',
  tlc_pi: 'Thermal lock controller, simple PI version',
  tlc_wdm: 'Wavelength search, then thermal lock controller',
  pi_lock_c: 'PI feedback',
  pi_lock: 'PI feedback',
  my_integral_lock: 'Integral-only feedback (tutorial)',
  wdm_supervisor: 'Wavelength search at start-up',
  mpc_c: 'Model predictive control',
  kalman_lqg_c: 'Kalman filter with LQG feedback',
  dither_lockin_c: 'Dither and lock-in feedback',
  'Open loop': 'No controller (heaters held fixed)',
  run: 'Single run',
  mc: 'Many sampled banks (Monte Carlo)',
  sweep: 'Parameter sweep',
  acceptance: 'Acceptance test',
  compare: 'Controller comparison',
  robust: 'Uncertain conditions',
  quasi_static: 'Steady-state survey',
  warm: 'Starts already locked',
  cold: 'Starts cold and unlocked',
});

// What each experiment does to the transmitter, and what a reader should look for. Keyed by the recorded name.
const experiments = {
  tlc_fallback: ['Controller forced into its backup PI mode at 30 ms',
    'Nothing disturbs the chip. At 30 ms the controller is told its main estimator has failed, so it hands over to a simple PI loop. Look for whether the rings stay locked through the handover.'],
  tlc_xpu_step: ['Die warms after a processor power step',
    'A neighbouring processor steps up its power and the whole die warms at 120 K/s. Every ring drifts the same way; look for how far the lock error moves before the heaters catch up.'],
  tlc_ext_common_aggressor: ['Whole die warms by 3 K',
    'All eight rings warm together by 3 K at 2200 K/s. Look for whether a shared temperature change is cancelled as well as a local one.'],
  tlc_ext_kick: ['Whole die jumps 10 K in 20 µs',
    'A deliberately harsh stress test: the die temperature jumps 10 K faster than the controller can act. Look for whether the rings come back to their own laser lines.'],
  tlc_ext_pd_fault: ['Ring 1 loses its monitor photodiode from 20 to 70 ms',
    'The controller is blind on ring 1 for 50 ms. Look for whether ring 1 holds its position and whether its neighbours are disturbed.'],
  tlc_squelch: ['Data stops on every ring from 10 to 30 ms',
    'With no data the modulator junctions and drivers make less heat, so the rings cool. Look for the lock error when the data stops and again when it returns.'],
  steady_tlc_faithful: ['Hold lock with nothing changing',
    'A quiet baseline at 25 °C with no disturbance. Any lock error here is the controller’s own noise and probing; compare the other experiments with this one.'],
  steady_tlc: ['Hold lock with nothing changing', 'A quiet baseline at 25 °C with no disturbance.'],
  steady_tlc_pi: ['Hold lock with nothing changing', 'A quiet baseline at 25 °C with no disturbance.'],
  steady_pi_lock: ['Hold lock with nothing changing',
    'A quiet baseline at 25 °C with no disturbance. Any lock error here is the controller’s own noise.'],
  tlc_hotspot_and_fade: ['Optical power drops 3 dB while a heater beside the monitors is hottest',
    'Two problems at once: local heating moves the rings while the light the controller measures halves. Look for whether the controller mistakes the power drop for detuning.'],
  tlc_power_step: ['Optical input power drops by 3 dB at 10 ms',
    'The light entering the chip halves, as after a fibre is disturbed. The rings absorb less light and cool, and the monitor signal halves. Look for a lock-error step at 10 ms.'],
  tlc_aligned_one_db: ['Optical input power drops by 1 dB at 10 ms',
    'The light entering the chip falls by about a fifth. Look for a lock-error step at 10 ms and how quickly it is removed.'],
  tlc_laser_drift: ['Laser wavelengths drift slowly',
    'A day of laser drift, compressed into 0.2 s. The rings must follow their lasers; look for a lock error that stays inside the band while the heater power changes.'],
  tlc_a1: ['A nearby heater switches on and off',
    'A heat source 30 µm from ring 0 runs one on/off cycle. Ring 0 is disturbed most and far rings least; look for the lock error of ring 0 at each edge.'],
  tlc_nearby_heater_cycle: ['A nearby heater switches on and off',
    'A heat source 30 µm from ring 0 runs one on/off cycle. Ring 0 is disturbed most and far rings least.'],
  tlc_a1_pd_adjacent: ['A heater beside the monitor photodiodes switches on and off',
    'The heat source sits beside ring 0’s monitor photodiode, so it warms the sensor as well as the ring. Look for a false reading that pulls the ring off target.'],
  tlc_monitor_heater_cycle: ['A heater beside the monitor photodiodes switches on and off',
    'The heat source sits beside ring 0’s monitor photodiode, so it warms the sensor as well as the ring.'],
  tlc_cold: ['Find and lock every ring from a cold start',
    'The heaters start off at 25 °C with every ring far from its laser. Look for how long each ring takes to lock and whether it locks to its own laser line.'],
  tlc_cold_campaign: ['Cold start across eight sampled banks',
    'The cold start is repeated on eight banks with randomly sampled manufacturing differences. Look for how many banks lock every ring.'],
  tlc_cold_wdm: ['Cold start with the wavelength search choosing the lines',
    'A comparison run: a wavelength search assigns each ring a laser line before feedback begins.'],
  a1_pi_lock: ['A nearby heater switches on and off', 'A heat source 30 µm from ring 0 runs one on/off cycle under simple PI feedback.'],
  nearby_heater_cycle_pi_lock: ['A nearby heater switches on and off', 'A heat source 30 µm from ring 0 runs one on/off cycle under simple PI feedback.'],
  acc_a1_slide10_aggressor: ['A nearby heater switches on and off',
    'Acceptance test. A heat source 30 µm from ring 0 cycles on and off; the rings must stay inside the lock band.'],
  acc_a2_808_aggressor: ['A nearby heater ramps up and down repeatedly',
    'Acceptance test. The nearby heat source ramps at 808 °C/s, a faster edge than the single cycle.'],
  acc_a3_laser_sweep: ['Laser wavelength sweeps across the ring resonance',
    'Acceptance test. The laser is swept instead of the ring, which traces the resonance shape through the monitor.'],
  acc_a4_soak: ['Slow heat-and-cool cycle of the whole bank',
    'Acceptance test. A 30-hour temperature cycle, compressed 100×, checks that the heaters have enough range at both extremes.'],
  acc_a6_connector_remate: ['Optical connector unplugged and reconnected',
    'Acceptance test. The input light changes in steps as a fibre connector is re-mated.'],
  acc_a7_reloma_plane: ['Optical contrast across temperature and bias',
    'A steady-state survey, not a time recording: the best contrast each ring can give at each temperature and junction bias.'],
  acc_b1_squelch: ['Data stops on every ring from 10 to 30 ms',
    'Acceptance test. With no data the junctions and drivers make less heat, so the rings cool.'],
  acc_b2_laser_failover: ['Switch to the backup laser',
    'Acceptance test. One laser line drops out and its spare takes over at a slightly different wavelength.'],
  acc_b3_xpu_power_step: ['Die warms after a processor power step',
    'Acceptance test. A neighbouring processor steps up its power and the whole die warms.'],
  acc_b5_cold_start: ['Find and lock every ring after power-up',
    'Acceptance test. The cold start is run at ambient temperatures from 0 to 105 °C.'],
  case_clock_test: ['Simulator check: time step at warm and cold start', 'A software check of the simulator, not a controller result.'],
  t_nojit: ['Simulator check: run without compiled code', 'A software check of the simulator, not a controller result.'],
  compare_locks: ['Compare controllers while a nearby heater cycles', 'Three controllers face the same nearby-heater cycle.'],
  mc_pi_lock: ['Hold lock across many sampled banks', 'The quiet baseline repeated on banks with randomly sampled manufacturing differences.'],
  nearby_heater_mc: ['A nearby heater cycles, across eight sampled banks',
    'The nearby-heater cycle repeated on eight banks with randomly sampled manufacturing differences.'],
  ones_density_steps: ['The fraction of ones in the data changes in steps',
    'More ones means a different average junction heat and average light in the ring. Look for a lock-error step at each change.'],
  quasi_static_lightmatter_2026: ['Steady-state survey across temperature and bias', 'A steady-state survey, not a time recording.'],
  robust_pi_lock: ['A nearby heater cycles, with uncertain heating conditions', 'The nearby-heater cycle repeated while the thermal assumptions are varied.'],
  soak_reuse_certificate: ['Check that the compressed temperature cycle is valid', 'A software check that the 100× time compression of the slow temperature cycle does not change the result.'],
  soak_window_hot: ['Hot end of the slow temperature cycle', 'Only the hottest part of the 30-hour temperature cycle, where the heaters have least room left.'],
  sweep_hypotheses: ['A nearby heater cycles, for several device assumptions', 'The nearby-heater cycle repeated for different resonance spacings and thermal responses.'],
  sweep_pi_gains: ['A nearby heater cycles, for several PI gains', 'The nearby-heater cycle repeated for a grid of feedback gains.'],
  swing_none: ['Data stops on ring 0, without the die temperature sensor', 'A comparison for the drive-interruption walkthrough.'],
  swing_probe: ['Data stops on ring 0, with the die temperature sensor', 'A comparison for the drive-interruption walkthrough.'],
  swing_pulse: ['Data stops on ring 0 for 2 ms',
    'The worked example from the tutorial. Ring 0 stops modulating for 2 ms, cools slightly, and must be brought back.'],
  swing_pulse_mc: ['Data stops on ring 0 for 2 ms, across sampled banks', 'The tutorial pulse repeated on banks with randomly sampled manufacturing differences.'],
  swing_pulse_sweep: ['Data stops on ring 0 for 2 ms, at two resonance splittings', 'The tutorial pulse repeated for two amounts of resonance splitting.'],
};
const slugOf = (id) => {
  const slug = String(id || '').split('/').pop().split('__')[0];
  return /^\d{8}T\d/.test(slug) || !slug.includes('-') ? '' : slug;
};
const units = [[/(\d)(ms|us|db|k|c)\b/g, (_, n, u) => n + ' ' + { ms: 'ms', us: 'µs', db: 'dB', k: 'K', c: '°C' }[u]], [/\bpi\b/g, 'PI'], [/\bg26\b/g, 'LIGHTMATTER_2026'], [/\bjit\b/g, 'JIT']];
/** Readable experiment name: the written title, else the run folder's own phrase, else the tidied identifier. */
export function experimentTitle(name, id) {
  if (experiments[name]) return experiments[name][0];
  const slug = slugOf(id);
  if (!slug) return label(name);
  const text = units.reduce((s, [a, b]) => s.replace(a, b), slug.replaceAll('-', ' '));
  return text[0].toUpperCase() + text.slice(1);
}
export const experimentPurpose = (name) => experiments[name]?.[1] || '';
Object.assign(names, { worlds: 'Sampled banks', nominal: 'Nominal bank (design values)', main: 'Main run' });
