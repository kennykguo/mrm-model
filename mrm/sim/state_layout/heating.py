# Map packed rows in the optical self-heating workspace to physical quantities.
from __future__ import annotations

from mrm.sim.state_layout.fields import (
    assembly_self_heating_row,
)

SH_ROWS = (
    # inputs written by the kernel in section optics_in (at the previous ring temperature)
    assembly_self_heating_row("p_in", "optics.SELF_HEATING_HEADER_INDEX_BUS_INPUT_POWER_OFFSET", "(B, L)", "W", "tick", "optics_in: drive.physics_prepare_ring_drive", "line_float.pchip",
      sym=r"P_{\mathrm{bus,in}}"),
    assembly_self_heating_row("t2", "optics.SELF_HEATING_RING_ROW_BUS_SEGMENT_POWER_TRANSMISSION", "(B, N)", "1", "frozen", "build: optics.packing_build_self_heating_optical_state",
      "pp.laser.bus_loss_per_m pp.layout.ring_spacing_on_bus_m pp.layout.bus_order",
      note="Set by mrm.plant.bank.engine_records.assembly_engine_records (phase.physics_bus_segment_power_transmission); not changed by the kernel."),
    assembly_self_heating_row("p1", "optics.SELF_HEATING_RING_ROW_PROBABILITY_OF_ONE", "(B, N)", "1", "tick", "optics_in: drive.physics_prepare_ring_drive", "ring_float.rho"),
    assembly_self_heating_row("tref", "optics.SELF_HEATING_RING_ROW_REFERENCE_TEMPERATURE", "(B, N)", "K", "tick", "optics_in: drive.physics_prepare_ring_drive", "ring_float.t_ring"),
    assembly_self_heating_row("s0", "optics.SELF_HEATING_RING_ROW_REFERENCE_THERMAL_TUNING_SLOPE", "(B, N)", "m/K", "tick", "optics_in: phase.physics_rebase_thermal_tuning_coefficients",
      "ring_float.t_ring P.ph_ring", sym=r"s(T_{\mathrm{ring}})"),
    assembly_self_heating_row("beta", "optics.SELF_HEATING_RING_ROW_RELATIVE_THERMAL_TUNING_CURVATURE", "(B, N)", "1/K", "tick", "optics_in: phase.physics_rebase_thermal_tuning_coefficients",
      "ring_float.t_ring P.ph_ring"),
    assembly_self_heating_row("phi0r", "optics.SELF_HEATING_RING_LINE_ROW_LEVEL_ZERO_REFERENCE_ROUND_TRIP_PHASE", "(B, N, L)", "rad", "tick", "optics_in: phase.physics_evaluate_binary_ring_optical_inputs_with_workspace",
      "P.ph_ring line_float.lam ring_float.t_ring ring_float.v_lo P.jt_grid P.jt_dn", sym=r"\phi_{\mathrm{ref}}(V_0)"),
    assembly_self_heating_row("phi1r", "optics.SELF_HEATING_RING_LINE_ROW_LEVEL_ONE_REFERENCE_ROUND_TRIP_PHASE", "(B, N, L)", "rad", "tick", "optics_in: phase.physics_evaluate_binary_ring_optical_inputs_with_workspace",
      "P.ph_ring line_float.lam ring_float.t_ring ring_float.v_hi P.jt_grid P.jt_dn", sym=r"\phi_{\mathrm{ref}}(V_1)"),
    assembly_self_heating_row("a0", "optics.SELF_HEATING_RING_LINE_ROW_LEVEL_ZERO_ROUND_TRIP_FIELD_TRANSMISSION", "(B, N, L)", "1", "tick", "optics_in: phase.physics_evaluate_binary_ring_optical_inputs_with_workspace",
      "P.ph_ring line_float.lam ring_float.t_ring ring_float.t_heater ring_float.v_lo P.jt_grid P.jt_al",
      sym=r"a(V_0)"),
    assembly_self_heating_row("a1", "optics.SELF_HEATING_RING_LINE_ROW_LEVEL_ONE_ROUND_TRIP_FIELD_TRANSMISSION", "(B, N, L)", "1", "tick", "optics_in: phase.physics_evaluate_binary_ring_optical_inputs_with_workspace",
      "P.ph_ring line_float.lam ring_float.t_ring ring_float.t_heater ring_float.v_hi P.jt_grid P.jt_al",
      sym=r"a(V_1)"),
    assembly_self_heating_row("e0", "optics.SELF_HEATING_RING_LINE_ROW_LEVEL_ZERO_ABSORBED_SHARE_OF_INTRINSIC_LOSS", "(B, N, L)", "1", "tick", "optics_in: phase.physics_evaluate_binary_ring_optical_inputs_with_workspace",
      "P.ph_ring ring_float.t_ring ring_float.t_heater ring_float.v_lo P.jt_grid P.jt_al",
      sym=r"\eta_{\mathrm{heat}}(V_0)"),
    assembly_self_heating_row("e1", "optics.SELF_HEATING_RING_LINE_ROW_LEVEL_ONE_ABSORBED_SHARE_OF_INTRINSIC_LOSS", "(B, N, L)", "1", "tick", "optics_in: phase.physics_evaluate_binary_ring_optical_inputs_with_workspace",
      "P.ph_ring ring_float.t_ring ring_float.t_heater ring_float.v_hi P.jt_grid P.jt_al",
      sym=r"\eta_{\mathrm{heat}}(V_1)"),
    assembly_self_heating_row("psi", "optics.SELF_HEATING_RING_LINE_ROW_COUPLER_PHASE", "(B, N, L)", "rad", "frozen", "build: optics.packing_build_self_heating_optical_state", "",
      note="mrm.plant.bank.engine_records.assembly_engine_records passes no coupler phase, so it is 0 and the kernel does not change it."),
    assembly_self_heating_row("k2t", "optics.SELF_HEATING_RING_LINE_ROW_THROUGH_COUPLER_POWER_COUPLING", "(B, N, L)", "1", "tick", "optics_in: phase.physics_evaluate_coupler_power_fractions", "P.ph_ring line_float.lam",
      note="Computed again only when a line wavelength changes (selfheat.lam_key).", sym=r"\kappa_t^2(\lambda_L)"),
    assembly_self_heating_row("k2d", "optics.SELF_HEATING_RING_LINE_ROW_DROP_COUPLER_POWER_COUPLING", "(B, N, L)", "1", "tick", "optics_in: phase.physics_evaluate_coupler_power_fractions", "P.ph_ring line_float.lam",
      note="Computed again only when a line wavelength changes (selfheat.lam_key).", sym=r"\kappa_d^2(\lambda_L)"),
    assembly_self_heating_row("trt", "optics.SELF_HEATING_RING_LINE_ROW_ROUND_TRIP_GROUP_DELAY", "(B, N, L)", "s", "tick", "optics_in: phase.physics_evaluate_binary_ring_optical_inputs_with_workspace",
      "P.ph_ring line_float.lam ring_float.t_ring", sym=r"\tau_{\mathrm{rt}}(\lambda_L)"),
    assembly_self_heating_row("dpl", "optics.SELF_HEATING_RING_LINE_ROW_PHASE_RESONANCE_WAVELENGTH_DERIVATIVE", "(B, N, L)", "rad/m", "tick", "optics_in: optical_state.physics_shifted_phase_sensitivity",
      "line_float.lam S.junction selfheat.trt", sym=r"\mathrm{d}\phi/\mathrm{d}\lambda_r"),
    assembly_self_heating_row("fwhm", "kernel.E_FWHM", "(B, N, L)", "m", "tick", "optics_in: drive.physics_prepare_ring_drive", "line_float.lam P.fwhm_hz",
      meaning="Linewidth lam_l^2 fwhm_hz / c of every ring at every line (the wrong-line window of Truth).",
      note="Computed again only when a line wavelength changes (selfheat.lam_key).",
      sym=r"\Delta\lambda_{\mathrm{FWHM}}"),
    assembly_self_heating_row("lam_key", "kernel.E_LAM", "(B, L)", "m", "cache", "optics_in: optical_state.cache_update_laser_wavelengths", "line_float.lam",
      meaning="Line wavelengths that selfheat.k2t, selfheat.k2d and selfheat.fwhm were computed for (cache key; nan: "
      "none)."),
    # outputs of the optics walk (written by the commit of each ring in the thermal step)
    assembly_self_heating_row("r_drop_sum", "optics.RING_OUTPUT_ROW_TOTAL_CLOCKWISE_DROP_POWER", "(B, N)", "W", "tick", "thermal: absorption.physics_commit_optical_power_for_tick",
      "selfheat.p_in selfheat.t2 selfheat.p1 selfheat.phi0r selfheat.phi1r selfheat.a0 selfheat.a1 selfheat.k2t "
      "selfheat.k2d selfheat.trt selfheat.psi ring_float.t_new P.bus_order "
      "", sym=r"P_{\mathrm{drop}}"),
    assembly_self_heating_row("r_abs_sum", "optics.RING_OUTPUT_ROW_TOTAL_ABSORBED_POWER", "(B, N)", "W", "tick", "thermal: absorption.physics_commit_optical_power_for_tick",
      "selfheat.p_in selfheat.t2 selfheat.p1 selfheat.phi0r selfheat.phi1r selfheat.a0 selfheat.a1 selfheat.e0 "
      "selfheat.e1 selfheat.k2t selfheat.k2d selfheat.trt selfheat.psi ring_float.t_new "
      "P.bus_order", sym=r"P_{\mathrm{abs}}"),
    assembly_self_heating_row("r_drop_sum1", "optics.RING_OUTPUT_ROW_LEVEL_ONE_TOTAL_CLOCKWISE_DROP_POWER", "(B, N)", "W", "tick", "thermal: absorption.physics_commit_optical_power_for_tick",
      "selfheat.p_in selfheat.t2 selfheat.phi1r selfheat.a1 selfheat.k2t selfheat.k2d selfheat.trt selfheat.psi "
      "ring_float.t_new P.bus_order"),
    assembly_self_heating_row("r_drop_sum0", "optics.RING_OUTPUT_ROW_LEVEL_ZERO_TOTAL_CLOCKWISE_DROP_POWER", "(B, N)", "W", "tick", "thermal: absorption.physics_commit_optical_power_for_tick",
      "selfheat.p_in selfheat.t2 selfheat.phi0r selfheat.a0 selfheat.k2t selfheat.k2d selfheat.trt selfheat.psi "
      "ring_float.t_new P.bus_order"),
    assembly_self_heating_row("rl_pin", "optics.RING_LINE_OUTPUT_ROW_INPUT_POWER", "(B, N, L)", "W", "tick", "thermal: absorption.physics_commit_optical_power_for_tick",
      "selfheat.p_in selfheat.t2 selfheat.p1 selfheat.phi0r selfheat.phi1r selfheat.a0 selfheat.a1 selfheat.k2t "
      "selfheat.k2d ring_float.t_new P.bus_order", sym=r"P_{\mathrm{in}}"),
    assembly_self_heating_row("rl_thru1", "optics.RING_LINE_OUTPUT_ROW_LEVEL_ONE_THROUGH_POWER", "(B, N, L)", "W", "tick", "thermal: absorption.physics_commit_optical_power_for_tick",
      "selfheat.rl_pin selfheat.phi1r selfheat.a1 selfheat.k2t selfheat.k2d selfheat.trt selfheat.psi ring_float.t_new",
      sym=r"P_{\mathrm{thru}}(V_1)"),
    assembly_self_heating_row("rl_thru0", "optics.RING_LINE_OUTPUT_ROW_LEVEL_ZERO_THROUGH_POWER", "(B, N, L)", "W", "tick", "thermal: absorption.physics_commit_optical_power_for_tick",
      "selfheat.rl_pin selfheat.phi0r selfheat.a0 selfheat.k2t selfheat.k2d selfheat.trt selfheat.psi ring_float.t_new",
      sym=r"P_{\mathrm{thru}}(V_0)"),
    assembly_self_heating_row("rl_pout1", "optics.RING_LINE_OUTPUT_ROW_LEVEL_ONE_BUS_OUTPUT_POWER", "(B, N, L)", "W", "tick", "thermal: absorption.physics_commit_optical_power_for_tick",
      "selfheat.rl_thru1 selfheat.p1 selfheat.phi0r selfheat.phi1r selfheat.a0 selfheat.a1 selfheat.k2t selfheat.k2d "
      "selfheat.t2 ring_float.t_new P.bus_order",
      note="uncertain: the downstream rings that shape this value are summarized as the same rows (every ring "
           "after this one on the bus).", sym=r"P_1"),
    assembly_self_heating_row("rl_pout0", "optics.RING_LINE_OUTPUT_ROW_LEVEL_ZERO_BUS_OUTPUT_POWER", "(B, N, L)", "W", "tick", "thermal: absorption.physics_commit_optical_power_for_tick",
      "selfheat.rl_thru0 selfheat.p1 selfheat.phi0r selfheat.phi1r selfheat.a0 selfheat.a1 selfheat.k2t selfheat.k2d "
      "selfheat.t2 ring_float.t_new P.bus_order",
      note="uncertain: the downstream rings that shape this value are summarized as the same rows (every ring "
           "after this one on the bus).", sym=r"P_0"),
    assembly_self_heating_row("l_pout", "optics.LASER_LINE_OUTPUT_ROW_BUS_OUTPUT_POWER", "(B, L)", "W", "tick", "thermal: absorption.physics_commit_optical_power_for_tick",
      "selfheat.p_in selfheat.t2 selfheat.p1 selfheat.phi0r selfheat.phi1r selfheat.a0 selfheat.a1 selfheat.k2t "
      "selfheat.k2d ring_float.t_new P.bus_order",
      sym=r"P_{\mathrm{bus,out}}"),
)
