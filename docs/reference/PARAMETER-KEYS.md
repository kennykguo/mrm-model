# Which fields can a preset or experiment contain?

Search for the quantity or setting you want to change. Physical fields carry their units in the field name. Settings govern the simulation or identify the device. Some fields are computed from others. The required column and the conditions in the description identify when a field belongs in a particular device. Generate the same table with `.venv/bin/mrm params keys`. To see the value and evidence for one parameter of the default device (`lightmatter_2026_eight_ring_transmitter`), use `.venv/bin/mrm params explain lightmatter_2026_eight_ring_transmitter FIELD`. [Describe a device](../how-to/DESCRIBE-A-DEVICE.md) · [Default values and sources](PARAMETER-VALUES.md)

<!-- keys:begin -->
| key | type | level | unit | rules | meaning |
|---|---|---|---|---|---|
| `meta.name` | str |  |  | setting | preset name |
| `meta.kind` | enum |  |  | setting; enum: preset, experiment, corner, private, test; default preset | preset: strict (no bare physical numbers); experiment: bare physical numbers become overrides; corner: an extends: file that only selects alternatives; private: NDA data (provenance private); test: unit-test preset |
| `meta.description` | str |  |  | setting | free text |
| `meta.sources` | map |  |  | setting | extra source keys declared by this file {key: citation} (private and test presets) |
| `meta.generation_mix` | str |  |  | setting | free text: which hardware generation each block comes from |
| `meta.inventory` | map |  |  | setting | completeness inventory of archive/docs/research/00_prior_notes_checklist.md: {section: {item: {status: key \| excluded \| unknown, keys: [...], reason: ...}}} (validated by tests/closure/test_presets.py) |
| `fidelity.self_heating` | enum |  |  | setting; enum: on; default on | absorbed light heats its ring during the implicit thermal step |
| `fidelity.thermo_optic_order` | enum |  |  | setting; enum: 2; default 2 | integrate the measured temperature-dependent resonance slope |
| `fidelity.thermal_model` | enum |  |  | setting; enum: interim; default interim | thermal response tied to the measured heater and crosstalk anchors |
| `fidelity.junction_model` | enum |  |  | setting; enum: analytic; default analytic | analytic depletion junction |
| `fidelity.optics_model` | enum |  |  | setting; enum: exact; default exact | exact two-direction add-drop ring |
| `fidelity.backscatter` | enum |  |  | setting; enum: on; default on | use the ring's physical mode splitting in the field equation |
| `fidelity.shot_noise` | enum |  |  | setting; enum: on; default on | photodiode shot noise from the collected current |
| `fidelity.pattern_noise` | enum |  |  | setting; enum: off, binomial, prbs7, prbs9, prbs15, prbs23, prbs31; default off | transmitted traffic pattern during one plant tick |
| `fidelity.data_modulation` | enum |  |  | setting; enum: mean; default mean | weight the optical responses of both data levels by mark density |
| `fidelity.nonlinear_optics` | enum |  |  | setting; enum: off; default off | TPA/FCA/Kerr excluded by the model's power bound |
| `fidelity.heater_anchor` | enum |  |  | setting; enum: fsr_integral; default fsr_integral | infer thermal resistance over the full measured free spectral range |
| `sim.dt_plant_s` | float |  | s | setting; required | plant tick; every hardware period and latency is a whole number of ticks |
| `sim.substep_policy` | enum |  |  | setting; enum: fixed; default fixed | update heat, optical fields and measurements on every plant tick |
| `sim.min_samples_per_dither_period` | int |  |  | setting; default 8 | historical dither sampling target saved with the timing inputs; it has no effect on a fixed-tick experiment |
| `sim.max_detuning_step_pm` | float |  | pm | setting; default 0.2 | detuning limit for the historical variable-step integrator; normal experiments advance every tick |
| `sim.reset_protocol` | enum |  |  | setting; enum: laser_ramp, branch_low, branch_high; default laser_ramp | start-up history of Plant.assembly_reset_trajectory(): laser_ramp (the lasers turn on over sim.reset_ramp_s with every heater at code_min), branch_low (lasers on at once, cold branch) or branch_high (lasers on at once, hot self-locked branch) |
| `sim.reset_ramp_s` | float |  | s | setting | laser turn-on ramp of laser_ramp (>= 10 tau_slow) |
| `channel_plan.center_thz` | float | global | thz |  | centre of the per-direction grid |
| `channel_plan.spacing_ghz` | float | global | ghz |  | line spacing seen by one ring bank |
| `channel_plan.n_lines` | int | global |  |  | lines per bank |
| `channel_plan.lines` | table (list: freq_thz, direction, source_laser, pol) | global |  |  | explicit line table (overrides centre/spacing) |
| `channel_plan.ring_to_line` | list_int | global |  |  | assigned line of each ring (default: identity) |
| `laser.power_per_line_dbm` | float | line | dbm | required | power per line at the laser-module output |
| `laser.line_offset_ghz` | float | line | ghz |  | static frequency error of each line from the grid |
| `laser.rin_db_per_hz` | float | die | db_per_hz |  | relative intensity noise |
| `laser.linewidth_mhz` | float | die | mhz |  | laser linewidth |
| `laser.tune.present` | bool |  |  | setting; default False | optional laser.tune actuator |
| `laser.tune.bits` | int | die |  | required if laser.tune.present=True | laser tuning DAC bits |
| `laser.tune.lsb_hz` | float | die | hz | required if laser.tune.present=True | laser tuning step per code |
| `optical_path.chip_input_loss_db` | float | die | db | required | laser output to the first ring (fibre, coupler, splitters) |
| `optical_path.bus_loss_db_per_mm` | float | die | db_per_mm |  | bus waveguide loss between rings |
| `optical_path.ring_spacing_on_bus_um` | float | die | um |  | bus length between adjacent rings |
| `ring.geometry.radius_um` | float | ring | um |  | ring radius = the phase reference radius r_ref of n_eff_bent; R3 |
| `ring.geometry.width_nm` | float | die | nm |  | rib/strip width (informational; sets the artefact) |
| `ring.geometry.film_nm` | float | die | nm |  | silicon film thickness (the cross-section hypotheses use 160 or 200) |
| `ring.geometry.slab_nm` | float | die | nm |  | rib slab thickness (0 for a strip) |
| `ring.geometry.xsec` | str |  |  | setting | cross-section hypothesis name (rib160, rib200, strip400x200, ...) |
| `ring.geometry.jacobian` | table | global |  |  | geometry Jacobian {d: [input names], of: {output: [one coefficient per input]}}: how each output moves per nm of each geometry error |
| `ring.geometry.jacobian_coupling` | table | global |  |  | second Jacobian block (coupling artefact) |
| `ring.optics.resonance_offset_nm` | float | ring | nm | required | cold-cavity blue offset: assigned line minus resonance, at the reference temperature and bias, heater off, P_in -> 0; R3 |
| `ring.optics.resonance_offset_ref_temp_c` | float | die | c | required | temperature at which resonance_offset_nm is defined |
| `ring.optics.resonance_offset_ref_bias_v` | float | die | v |  | reverse bias at which resonance_offset_nm is defined |
| `ring.optics.n_eff` | float | ring |  | required | effective index of the bent mode at the resonance, T_ref; R3 |
| `ring.optics.n_g` | float | ring |  |  | group index of the bent mode; R1, R3 |
| `ring.optics.dn_g_dlambda_per_nm` | float | ring | per_nm |  | group-index dispersion |
| `ring.optics.fsr_nm` | float | ring | nm |  | FSR in wavelength at the assigned line wavelength, i.e. at the locked resonance (optional R3 member; FSR_lambda = lambda_line^2 FSR/c) |
| `ring.optics.fsr_thz` | float | ring | thz |  | FSR in frequency (optional R3 member; the FSR hypothesis windows of uncertainty.fsr are in THz) |
| `ring.optics.order` | int | ring |  | derived only | longitudinal order m = round(n_eff*L/lambda_res) (R3) |
| `ring.optics.q_loaded` | float | ring |  |  | loaded Q at reference conditions; R4 |
| `ring.optics.q_intrinsic` | float | ring |  |  | intrinsic Q; R4 (derived from the loss budget when it is given) |
| `ring.optics.q_through` | float | ring |  |  | through-coupler Q; R4 |
| `ring.optics.q_drop` | float | ring |  |  | drop-coupler Q; R4 |
| `ring.optics.kappa_d_over_kappa` | float | ring |  |  | drop decay rate over total decay rate (sets q_drop = q_loaded/x) |
| `ring.optics.dln_kappa2_through_dlambda_per_nm` | float | ring | per_nm |  | through-coupler dispersion d ln K^2/d lambda, evaluated at each line |
| `ring.optics.dln_kappa2_drop_dlambda_per_nm` | float | ring | per_nm |  | drop-coupler dispersion |
| `ring.optics.dln_alpha_dt_ring_per_k` | float | ring | per_k |  | loss change with the mode-weighted ring temperature |
| `ring.optics.dln_alpha_dt_heater_per_k` | float | ring | per_k |  | loss change with the ROM heater temperature |
| `ring.optics.loss_budget.alpha_fca_db_per_cm` | float | ring | db_per_cm |  | free-carrier absorption of the junction at the reference bias |
| `ring.optics.loss_budget.alpha_other_abs_db_per_cm` | float | ring | db_per_cm |  | other heat-producing absorption (heater doping, silicide, metal, surface states) |
| `ring.optics.loss_budget.alpha_scatter_db_per_cm` | float | ring | db_per_cm |  | sidewall scattering (no heat) |
| `ring.optics.loss_budget.alpha_bend_radiation_db_per_cm` | float | ring | db_per_cm |  | bend and slab radiation (no heat) |
| `ring.optics.heat_fraction` | float | ring |  |  | eta = heat-producing loss / intrinsic loss (derived from the budget, or given with q_intrinsic when no component is given) |
| `ring.optics.index_weight_oxide` | float | ring |  |  | dn_eff/dn_SiO2 of the bent mode (solver; used only by the implied_index_weight diagnostic) |
| `ring.optics.dn_eff_dt_per_k` | float | ring | per_k | derived only | thermo-optic coefficient of the bent mode at T0 (R1); never set it |
| `ring.optics.alpha_l_per_k` | float | die | per_k |  | ring length expansion at T0, substrate-clamped |
| `ring.optics.alpha_l_slope_per_k2` | float | die | per_k2 | required | d alpha_L / dT |
| `ring.optics.backscatter_splitting_ghz` | float | ring | ghz |  | CW/CCW mode splitting 2\|beta\|/2pi (not the coupling rate) |
| `ring.optics.backscatter_orders` | int |  |  | setting; default 5 | M_b: number of independent complex beta values, one per longitudinal order, repeated periodically over the orders (use 5 or more) |
| `ring.thermal.dlambda_dt_pm_per_k` | float | ring | pm_per_k | required | s0 = dlambda/dT at the ring temperature T0: the single thermo-optic anchor (R1) |
| `ring.thermal.dlambda_dt_ref_ring_temp_c` | float | die | c | required | T0 of s0 |
| `ring.thermal.dlambda_dt_beta_per_k` | float | die | per_k | required | beta of s(T) = s0*(1+beta*(T-T0)) |
| `ring.thermal.z_heater_ring_k_per_mw` | float | ring | k_per_mw | derived only | Z_heater->ring(0) (R2) |
| `ring.thermal.t_ring_lock_c` | float | ring | c | derived only | ring temperature at lock when the ambient is the offset reference temperature (diagnostic) |
| `ring.thermal.z_ratio_opt_heater` | float | die |  | required | Z_opt->ring(0)/Z_heater->ring(0) (>= 1 for an external heater, by reciprocity) |
| `ring.thermal.reference_rise_frac` | float | die | frac |  | fraction of the ring's mode-weighted temperature rise registered by the thermometer behind Lightmatter's printed degC values (hypothesis H86_sensor: 0.77-0.86; 1 = the ring itself). Not used by the plant; replicas and degC scenario targets read it from PlantParams.values |
| `ring.thermal.family` | enum |  |  | setting; per-world switch; enum: inring_noundercut, silicide_undercut, metal_above; default inring_noundercut | heater family hypothesis |
| `ring.thermal.stack` | enum |  |  | setting; per-world switch; enum: side_by_side, stacked_eic; default side_by_side | die-stack hypothesis |
| `ring.thermal.tau_fast_s` | float | die | s | required | interim model, heater-to-own-ring path: fast pole |
| `ring.thermal.share_fast_frac` | float | die | frac | required | interim model, heater-to-own-ring path: DC share of the fast pole |
| `ring.thermal.tau_slow_s` | float | die | s | required | interim model, heater-to-own-ring path: slow pole |
| `ring.thermal.tail_tau_s` | float | die | s | required | interim model, heater-to-own-ring path: die/package tail pole |
| `ring.thermal.tail_share_frac` | float | die | frac | required | interim model, heater-to-own-ring path: DC share of the tail (slow share = 1 - fast - tail) |
| `ring.thermal.selfheat_tau_s` | float | die | s | required | sub-us waveguide-core pole of the optical self-heating path |
| `ring.thermal.selfheat_share_frac` | float | die | frac |  | DC share of Z_opt in the sub-us pole (rest follows the heater poles); absent: (z - 1)/z, the largest passive share (mrm.plant.thermal.InterimRom) |
| `ring.thermal.heater_self_ratio` | float | die |  |  | R_th,H / Z_heater->ring(0): heater resistor observing its own heater |
| `ring.thermal.heater_node_tau_s` | float | die | s |  | extra pole of the heater-resistor observer |
| `ring.thermal.xt_next_frac` | float | die | frac |  | interim crosstalk to the second rank of neighbours |
| `ring.thermal.site_ref_um` | float | die | um |  | interim site coupling: equals xt_nearest_frac at this distance |
| `ring.thermal.site_max_frac` | float | die | frac |  | interim site coupling cap |
| `ring.thermal.site_floor_frac` | float | die | frac |  | interim site coupling floor at long range (die sensors, far sites), fraction of the self DC: the package term; absent: xt_floor_frac |
| `ring.thermal.pd_offset_um` | list_float | global | um |  | monitor PD offset from the ring centre (x, y) |
| `ring.thermal.temp_sensor_offset_um` | list_float | global | um |  | ring-attached sensor offset (x, y) |
| `ring.thermal.driver_offset_um` | list_float | global | um |  | driver offset from the ring centre (x, y) |
| `ring.thermal.xt_tau_law` | enum |  |  | setting; enum: capped; default capped | monotone time constant with distance and a far-field cap |
| `ring.thermal.crosstalk_dynamics` | enum |  |  | setting; enum: imec; default imec | first-order response anchored to imec crosstalk data |
| `ring.thermal.scaling_hypothesis` | enum |  |  | setting; per-world switch; enum: resistance, capacitance, independent; default resistance | how tau scales with the residue |
| `ring.thermal.xt_nearest_frac` | float | die | frac | required | interim crosstalk to the nearest neighbour, fraction of the self DC |
| `ring.thermal.xt_floor_frac` | float | die | frac | required | interim crosstalk floor to every other ring |
| `ring.thermal.xt_tau_ref_s` | float | die | s | required | tau_xt = max(xt_tau_min_s, xt_tau_ref_s*(d/xt_dist_ref_um)^2), d the heat-source-to-victim distance (centre distance less the ring radii) |
| `ring.thermal.xt_dist_ref_um` | float | die | um | required | reference heat-source-to-victim distance of xt_tau_ref_s (imec: 60 um at a 100 um pitch) |
| `ring.thermal.xt_tau_min_s` | float | die | s | required | floor of the crosstalk time constant |
| `ring.thermal.xt_tau_far_s` | float | die | s |  | crosstalk time constant beyond xt_far_um (absent: the printed X2 table, see mrm.plant.thermal.physics_crosstalk_time_constant_s) |
| `ring.thermal.xt_far_um` | float | die | um |  | distance beyond which xt_tau_far_s applies |
| `ring.thermal.transport_delay_s` | float | die | s |  | optional per-pair transport delay |
| `ring.heater.p_fsr_mw` | float | ring | mw | required | heater power per FSR: the heater anchor (R2) |
| `ring.heater.p_fsr_ref_temp_c` | float | die | c | required | stage temperature of the P_FSR measurement (fsr_integral form) |
| `ring.heater.p_fsr_ref_wavelength_nm` | float | die | nm |  | wavelength of the line the P_FSR measurement was made on: R2 takes FSR_lambda there, so the efficiency and Z_heater->ring are the same on every line (absent: each ring's line) |
| `ring.heater.efficiency_nm_per_mw` | float | ring | nm_per_mw | derived only | FSR/P_FSR (R2; derived) |
| `ring.heater.r_cold_ohm` | float | ring | ohm | required | heater resistance at r_ref_temp_c |
| `ring.heater.r_ref_temp_c` | float | die | c | required | temperature of r_cold_ohm |
| `ring.heater.tcr_per_k` | float | die | per_k | required | R = R0*(1 + tcr*(T_heater - T_ref)) |
| `ring.heater.driver_mode` | enum |  |  | setting; per-world switch; enum: voltage, current, power; default voltage | heater driver law hypothesis: the quantity the DAC code sets |
| `ring.heater.full_scale_v` | float | die | v | required if ring.heater.driver_mode=voltage | DAC full scale in voltage drive |
| `ring.heater.full_scale_a` | float | die | a | required if ring.heater.driver_mode=current | DAC full scale in current drive |
| `ring.heater.full_scale_w` | float | die | w | required if ring.heater.driver_mode=power | DAC full scale in power drive |
| `ring.heater.dac_bits` | int | die |  | required | heater DAC resolution |
| `ring.heater.code_min` | int | die |  |  | lowest code (a hardware limit, not the measured demand) |
| `ring.heater.code_max` | int | die |  |  | highest code |
| `ring.heater.slew_codes_per_s` | float | die | codes_per_s |  | hardware slew limit (absent: unlimited) |
| `ring.heater.settle_tau_s` | float | die | s |  | analog settle filter |
| `ring.heater.latency_s` | float | die | s | required; whole ticks (period) | DAC latency (the only place this delay is stated) |
| `ring.heater.dac_inl_lsb` | float | die | lsb |  | DAC INL |
| `ring.heater.dac_dnl_lsb` | float | die | lsb |  | DAC DNL |
| `ring.heater.dac_max_update_hz` | float | die | hz |  | max DAC update rate |
| `ring.heater.driver_compliance_v` | float | die | v |  | current-drive headroom |
| `ring.heater.readback.present` | bool |  |  | setting; default False | heater V/I readback |
| `ring.heater.readback.adc_bits` | int | die |  | required if ring.heater.readback.present=True | readback ADC bits |
| `ring.heater.readback.v_full_scale_v` | float | die | v |  | readback voltage full scale |
| `ring.heater.readback.i_full_scale_a` | float | die | a |  | readback current full scale |
| `ring.heater.readback.rate_hz` | float | die | hz | whole ticks (rate) | readback rate |
| `ring.heater.readback.latency_s` | float | die | s | whole ticks (period) | readback latency |
| `ring.heater.readback.noise_rms_codes` | float | die | codes |  | readback ADC noise per sample (absent -> 0) |
| `ring.heater.readback.average` | bool |  |  | setting; default False | readback ADC averages V and I over its sample period (boxcar) instead of a track-and-hold of the last tick (mrm.plant.sensing.ReadbackHw) |
| `ring.junction.fill_fraction` | float | ring |  | required | fraction of the circumference occupied by the PN junction |
| `ring.junction.eff_at_0v_pm_per_v` | float | ring | pm_per_v | required | dlambda/dV at 0 V for the analytic law |
| `ring.junction.v_bi_v` | float | die | v | required | built-in voltage |
| `ring.junction.depletion_exponent` | float | die |  | required | m of dlambda = A*((V+Vbi)^m - Vbi^m). Charge control (dlambda ~ removed charge) gives 1/2 for an abrupt junction and 2/3 for a linearly graded one (docs/research/03_MRM_COMPACT_MODELS.md, 'Efficiency against bias: the charge-control form'). An earlier design note used 1/3..1/2, the depletion-width exponents. The bounds [1/3, 2/3] cover both: the span mrm.plant.electrical.assembly_analytic_junction_table accepts |
| `ring.junction.dqi_dv_frac_per_v` | float | ring | frac_per_v |  | relative Q_i change per volt |
| `ring.junction.loss_ratio_q` | float | die |  |  | q = lambda*d_alpha/(4 pi d_n) of the plasma effect |
| `ring.junction.capacitance_at_0v_ff` | float | ring | ff |  | junction capacitance |
| `ring.junction.series_resistance_ohm` | float | ring | ohm |  | junction series resistance |
| `ring.monitor.responsivity_a_per_w` | float | ring | a_per_w | required | drop PD responsivity |
| `ring.monitor.gain_scale` | float | die |  |  | lumped monitor-gain nuisance factor |
| `ring.monitor.dark_i0_na` | float | die | na |  | dark current at dark_t0_c |
| `ring.monitor.dark_t0_c` | float | die | c |  | reference temperature of dark_i0_na |
| `ring.monitor.dark_activation_ev` | float | die | ev |  | Arrhenius activation energy of the dark current |
| `ring.monitor.background_fraction` | float | ring |  |  | stray light at the PD, as a fraction of the total bus power at the ring (all lines, not one line; i += gain_scale R f P_bus) |
| `ring.monitor.afe_type` | enum |  |  | setting; enum: rc, integrate_dump; default integrate_dump | monitor analog front end: rc (first-order filter) or integrate_dump (boxcar integrator, dumped at each ADC sample) |
| `ring.monitor.integration_window_s` | float | die | s | required if ring.monitor.afe_type=integrate_dump; whole ticks (period) | integrate-and-dump boxcar length |
| `ring.monitor.afe_tau_s` | float | die | s | required if ring.monitor.afe_type=rc | RC front-end time constant |
| `ring.monitor.adc_rate_hz` | float | die | hz | required; whole ticks (rate) | monitor ADC sample rate |
| `ring.monitor.adc_latency_s` | float | die | s | required; whole ticks (period) | conversion latency (the only place this delay is stated) |
| `ring.monitor.adc_bits` | int | die |  | required | monitor ADC bits |
| `ring.monitor.adc_full_scale_ua` | float | die | ua | required | PD current at ADC full scale |
| `ring.monitor.adc_offset_codes` | float | ring | codes |  | ADC offset |
| `ring.monitor.adc_gain_error_frac` | float | ring | frac |  | ADC gain error |
| `ring.monitor.adc_inl_lsb` | float | die | lsb |  | ADC INL |
| `ring.monitor.adc_dnl_lsb` | float | die | lsb |  | ADC DNL |
| `ring.monitor.input_noise_pa_per_rt_hz` | float | die | pa_per_rt_hz |  | input-referred current noise density |
| `ring.monitor.flicker_corner_hz` | float | die | hz |  | 1/f corner |
| `ring.monitor.adc_ref_tempco_ppm_per_k` | float | die | ppm_per_k |  | tempco of the ADC reference about 25 degC, at the temperature of ring.monitor.adc_ref_site |
| `ring.monitor.adc_ref_site` | enum |  |  | setting; enum: package_base, monitor_pd; default package_base | where the monitor ADC reference sits, i.e. the temperature its tempco sees: package_base = thermal.t_base_k + thermal.xpu_rise_k (a converter on its own die beside the PIC; its own dissipation is not modelled); monitor_pd = each ring's PD observer (one converter per ring, next to its PD) |
| `ring.monitor.pga_gains` | list_float | global |  |  | PGA gain steps |
| `ring.monitor.adc_mux.channels_per_adc` | int | die |  |  | rings per converter: ring n on converter n // C; they share its DNL and INL; round_robin needs C x integration window <= the ADC period |
| `ring.monitor.adc_mux.order` | enum |  |  | setting; enum: round_robin, bank; default round_robin | mux order |
| `ring.monitor.baseline_ua` | float | die | ua |  | analog baseline current subtracted before the PGA and ADC (PAT-2 i_os,det); absent -> 0 |
| `ring.monitor.stuck_flagged` | bool |  |  | setting; default True | a stuck converter clears monitor_valid; false = silent |
| `ring.monitor.flicker_band_min_hz` | float |  | hz | setting; default 0.001 | lowest pole of the 1/f noise synthesis (mrm.plant.sensing) |
| `ring.monitor.reference_tap.present` | bool |  |  | setting; default False | reference-tap PD on the bus before the bank; not built in the engine yet: true is refused when the plant is built (docs/reference/HOW-A-RUN-WORKS.md, 'Features not built yet') |
| `ring.monitor.reference_tap.coupling_frac` | float | die | frac | required if ring.monitor.reference_tap.present=True | bus power fraction tapped to the reference PD |
| `ring.monitor.reference_tap.responsivity_a_per_w` | float | die | a_per_w |  | reference PD responsivity (absent: the drop PD's) |
| `ring.monitor.reference_tap.dark_i0_na` | float | die | na |  | reference PD dark current (absent: the drop PD's) |
| `ring.bias_dac.bits` | int | die |  | required | bias DAC bits |
| `ring.bias_dac.v_min_v` | float | die | v | required | bias range low end (printed LIGHTMATTER_2026 axis) |
| `ring.bias_dac.v_max_v` | float | die | v | required | bias range high end |
| `ring.bias_dac.update_rate_hz` | float | die | hz | whole ticks (rate) | bias DAC update rate |
| `ring.bias_dac.latency_s` | float | die | s | required; whole ticks (period) | bias DAC latency (the only place this delay is stated) |
| `ring.bias_dac.slew_v_per_s` | float | die | v_per_s |  | bias slew limit |
| `ring.bias_dac.settle_tau_s` | float | die | s |  | bias settle filter |
| `ring.bias_dac.noise_rms_codes` | float | die | codes |  | bias DAC output noise |
| `driver.output_resistance_ohm` | float | die | ohm |  | driver output resistance |
| `driver.static_power_mw` | float | die | mw |  | driver static power |
| `driver.energy_per_transition_fj` | float | die | fj |  | driver energy per transition |
| `driver.swing_pp_v` | float | ring | v |  | junction peak-to-peak swing |
| `driver.site` | str |  |  | setting | layout site of the driver |
| `driver.level_convention` | enum |  |  | setting; per-world switch; enum: centered, one_sided; default centered | NRZ levels: centered (bias +- Vpp/2) or one_sided (bias - Vpp and bias) |
| `temp_sensors` | table (list: name, site, attach, type, sample_rate_hz, latency_s, noise_rms_k, flicker_corner_hz, resolution_k, offset_sigma_k, gain_error_sigma_frac, self_heating_k, adc_bits, code_zero_c) | global |  |  | temperature sensors |
| `layout.ring_pitch_um` | float | global | um |  | ring pitch of the default straight bank |
| `layout.sites` | table (map: x_um, y_um, kind, note) | global |  |  | named sites {name: {x_um, y_um, kind}}; rings default to ring<i> on a line at ring_pitch_um |
| `array.n_rings` | int | global |  | required | rings per bank |
| `array.bus_order` | list_int | global |  |  | order of the rings along the bus (default: identity) |
| `array.heater_total_power_max_w` | float | die | w |  | die heater power limit |
| `array.heater_supply_current_max_a` | float | die | a |  | die heater supply current limit |
| `controller_interface.update_rate_hz` | float |  | hz | setting; whole ticks (rate) | controller rate (a whole number of ticks) |
| `controller_interface.bind.tx.heater` | enum |  |  | setting; enum: controller; default controller | who drives tx.heater |
| `controller_interface.bind.tx.bias` | enum |  |  | setting; enum: scenario, controller; default scenario | who drives tx.bias |
| `controller_interface.bind.laser.tune` | enum |  |  | setting; enum: scenario, controller; default scenario | who drives laser.tune |
| `controller_interface.bind.tx.assignment` | enum |  |  | setting; enum: scenario, controller; default scenario | who drives tx.assignment (the line of each ring) |
| `controller_interface.bind.datapath.bitstat_threshold` | enum |  |  | setting; enum: controller, scenario; default controller | who drives datapath.bitstat_threshold |
| `controller_interface.bind.monitor.pga_select` | enum |  |  | setting; enum: controller, scenario; default controller | who drives monitor.pga_select |
| `controller_interface.expose` | list_str |  |  | setting | sensor channels the controller may read (default: all bound) |
| `controller_interface.knowledge` | list_str |  |  | setting | knowledge tokens: what the controller may know (for example model_nominal) |
| `controller_interface.schedule` | enum |  |  | setting; enum: simultaneous, round_robin; default simultaneous | simultaneous: each controller edge updates every ring; round_robin: edge j updates ring j % N |
| `controller_interface.on_out_of_range` | enum |  |  | setting; enum: clip, error; default clip | an out-of-range controller command is clipped, or raises an error |
| `controller_interface.tick_jitter_s` | float |  | s | setting | largest delay of a controller edge from its nominal tick |
| `controller.name` | str |  |  | setting | registry name or module:Class |
| `controller.params` | map |  |  | setting | controller parameters (validated by the controller) |
| `scenario.name` | str |  |  | setting | registry name |
| `scenario.stack` | list_str |  |  | setting | scenario stack |
| `scenario.params` | map |  |  | setting | scenario parameters (validated by the scenario registry) |
| `scenario.time_compression` | float |  |  | setting; default 1.0 | speed-up of the slow exogenous signals (ramps, drift) only; never of the plant time constants or the controller rate |
| `scenario.ambient_c` | float |  | c | setting | constant ambient when no scenario sets it |
| `scenario.bias_v` | float |  | v | setting; forbidden if controller_interface.bind.tx.bias=controller | absolute bias when the scenario owns tx.bias |
| `scenario.bias_offset_v` | float |  | v | setting | additive bias offset (always allowed) |
| `scenario.aggressor` | map |  |  | setting | aggressor heat source (power into the thermal model) |
| `scenario.target` | map |  |  | setting | aggressor target at the victim ring {units: resonance \| temperature, trajectory, ...}; the aggressor power waveform is calibrated to meet it |
| `scenario.external_reflection` | map |  |  | setting | external reflection at the bus output {r_db, phase_drift_rad_per_s}; not built: the engine does not read it |
| `metrics.reloma_definition` | enum |  |  | setting; enum: oma_over_pin; default oma_over_pin | relOMA definition: oma_over_pin (relOMA = OMA / P_in) |
| `metrics.ber_sample_period_s` | float |  | s | setting; default 2.0 | LIGHTMATTER_2026 instrument interval |
| `metrics.lock_threshold_pm` | float |  | pm | setting | lock excursion threshold |
| `metrics.hysteresis_pm` | float |  | pm | setting | excursion hysteresis |
| `metrics.allowed_assignments` | enum |  |  | setting; enum: fixed, cyclic, any; default fixed | which ring-to-line assignments count as correct |
| `metrics.lock_reference` | enum |  |  | setting; enum: line, oracle, target; default line | reference of the lock error: the line, the oracle operating point, or metrics.lock_target_pm (mrm.sim.metrics) |
| `metrics.lock_target_pm` | float |  | pm | setting | lock-error reference detuning (pm) when metrics.lock_reference is target |
| `experiment.kind` | enum |  |  | setting; enum: run, sweep, mc, compare, robust, acceptance, locked_steady_state; default run | experiment type |
| `experiment.duration_s` | float |  | s | setting | simulated duration |
| `experiment.batch` | int |  |  | setting | batch size B |
| `experiment.n_mc` | int |  |  | setting | Monte Carlo worlds |
| `experiment.seeds.device` | int |  |  | setting | device (variation) seed base |
| `experiment.seeds.uncertainty` | int |  |  | setting | world seed base |
| `experiment.seeds.noise` | int |  |  | setting | noise seed base |
| `experiment.seeds.scenario` | int |  |  | setting | scenario seed base |
| `experiment.uncertainty` | enum |  |  | setting; enum: nominal, sample, lhs; default sample | how to choose each device’s uncertain design values |
| `experiment.variation` | enum |  |  | setting; enum: off, sample; default sample | per-device variation on or off |
| `experiment.grid` | map |  |  | setting | sweep grid {path: [values]} |
| `experiment.controllers` | list_str |  |  | setting | controllers of a compare experiment |
| `experiment.start` | enum |  |  | setting; enum: cold, cold_settled, warm | start state: cold (code_min, reset protocol, cold lags), cold_settled (code_min, settled, branch_low), warm (steady-state lock codes, settled, branch_high); default: the scenario's ResetSpec |
| `experiment.n_threads` | int |  |  | setting | kernel worker threads (default os.cpu_count()) |
| `experiment.score_from_s` | float |  | s | setting | the metrics accumulate from this time (runner score_from_s) |
| `experiment.convergence_certificate` | str |  |  | setting | run directory whose time-compression convergence certificate covers this compressed scenario and plant |
| `experiment.compression_factors` | list_float |  |  | setting; default (1.0, 10.0, 100.0) | time-compression factors of the convergence experiment |
| `experiment.histogram` | bool |  |  | setting; default False | detuning histogram accumulators |
| `experiment.oracle` | bool |  |  | setting; default True | in-kernel oracle (OMA penalty, lock_reference oracle) |
| `experiment.p_in_w` | float |  | w | setting | locked_steady_state: power per line at the chip (default the plant's own) |
| `experiment.max_worlds_per_plant` | int |  |  | setting; default 512 | largest B in one Plant (Monte Carlo chunk) |
| `experiment.rank_metrics` | list_str |  |  | setting | compare: world metrics to rank by (lower is better; mrm.sim.experiment.RANKABLE) |
| `datapath.bitrate_gbps` | float | die | gbps |  | line rate (LIGHTMATTER_2026: 50 Gb/s NRZ) |
| `datapath.bitstat_window_bits` | int | die |  |  | bit-statistics window |
| `datapath.error_count_period_s` | float | die | s | whole ticks (period) | error-counter period (LIGHTMATTER_2026: 2.0 s) |
| `datapath.error_count_latency_s` | float | die | s | whole ticks (period) | error-counter latency (the only place this delay is stated) |
| `datapath.transition_density` | float | die |  |  | mean transition density of the traffic |
| `datapath.rx_sensitivity_oma_dbm` | float | ring | dbm |  | receiver OMA sensitivity at datapath.ber_ref, per lane |
| `datapath.ber_ref` | float | die |  |  | BER at which rx_sensitivity_oma_dbm is quoted |
| `datapath.link_loss_db` | float | die | db |  | loss from the TX bus output to the RX PD (the OMA reference planes) |
| `datapath.ber_floor` | float | die |  |  | BER floor of the error counter |
| `datapath.bitstat_bw_ghz` | float | die | ghz |  | bandwidth of the bit-rate sampler of the bit statistics |
| `datapath.bitstat_noise_pa_per_rt_hz` | float | die | pa_per_rt_hz |  | input noise density of the bit-rate sampler (absent: the monitor TIA density) |
<!-- keys:end -->
