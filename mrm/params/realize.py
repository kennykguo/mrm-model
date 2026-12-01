# build the SI parameter arrays that the plant uses.
# `realize` turns a config into `PlantParams` for B simulated worlds.
# each world combines one set of uncertain design values with one device's fabrication errors.
# uncertainty is shared by the rings in a world.
# device variation can differ by ring or line.
# the order is base values, world uncertainty, optional sweep, device variation, SI conversion, physical relations, parameter groups, then consistency checks.
# solve relations after sampling so derived values agree with the sampled inputs.
# geometry variation also needs a nominal-device solve to hold mask radius and mode order while moving the couplers and material properties.
# arrays usually have shape `(B, N)` per ring, `(B, L)` per laser line, or `(B, 1)` per die.
# parameter-group arrays are read-only.
# field names state units.
# thermal assembly also receives layout distances in um for its API.
# counter-based draws use the world seed, stream, entry name, axis index, and slot.
# adding an entry leaves other draws unchanged.
# a batch element matches a run with its own seed.
# Latin-hypercube sampling is the exception — it uses the first uncertainty seed to distribute draws across the whole batch.
# config imports are deferred so plant code can import parameter types directly.
from __future__ import annotations

from typing import Any

import numpy as np

from mrm.params import relations, schema
from mrm.params.config import Config
from mrm.params.configuration.choices import _assembly_hypothesis_choices, packing_hypothesis_input
from mrm.params.realization.relation_worlds import solver_world_relations
from mrm.params.realization.distributions import helper_uncertainty_quantile
from mrm.params.realization.checks import (
    _validation_finite_device_inputs,
    _assembly_si_inputs,
)
from mrm.params.realization.geometry import (
    _JACOBIAN_INPUT_DIMS,
    JACOBIAN_TARGETS,
    _apply_geometry,
    _apply_variation,
    _backscatter_rb,
)
from mrm.params.realization.hardware import (
    _heater,
    _junction,
    _monitor,
    _period_ticks,
    _temp_sensors,
    _timing,
)
from mrm.params.realization.heat import (
    SELFHEAT_LAG_GAIN_MAX,
    _assemble_thermal,
    _selfheat_lag_gain,
)
from mrm.params.realization.layout import (
    WORLD_VARIABLES,
    _assembly_device_layout,
    _assembly_wavelength_derivations,
    _assembly_line_metadata,
    assembly_line_frequencies_hz,
)
from mrm.params.realization.properties import (
    BiasDacParams,
    DatapathParams,
    FidelityFlags,
    HeaterParams,
    JunctionParams,
    LaserParams,
    LayoutParams,
    MonitorParams,
    OpticsParams,
    PlantParams,
    RealizeError,
    TempSensorParams,
    ThermalInputs,
    ThermalParams,
    TimingParams,
    _freeze,
)
from mrm.params.realization.world_design import assembly_latin_hypercube_columns
from mrm.params.realization.world_draws import (
    _helper_broadcast_device_input,
    _helper_uncertainty_uniforms,
    _helper_nominal_draw,
    _assembly_device_seeds,
)
from mrm.units import C0

__all__ = [
    'BiasDacParams',
    'DatapathParams',
    'FidelityFlags',
    'HeaterParams',
    'JACOBIAN_TARGETS',
    'JunctionParams',
    'LaserParams',
    'LayoutParams',
    'MonitorParams',
    'OpticsParams',
    'PlantParams',
    'RealizeError',
    'SELFHEAT_LAG_GAIN_MAX',
    'TempSensorParams',
    'ThermalInputs',
    'ThermalParams',
    'TimingParams',
    'WORLD_VARIABLES',
    '_JACOBIAN_INPUT_DIMS',
    'assembly_line_frequencies_hz',
    'realize',
]


# build parameter groups and diagnostics for B worlds in SI units.
# `cfg` is a validated config.
# `batch` is B.
# `seeds` accepts an integer, a `(B,)` seed array, or separate device and uncertainty seeds in a mapping.
# `grid` supplies B values per path in config units after uncertainty and before device variation.
# `uncertainty` selects nominal values, independent sampling, or a Latin hypercube.
# `variation` is off or sampled.
# omitted modes use the experiment settings.
# `thermal_hook` can use the plant assembly automatically, supply a compatible module, or be None to retain only the thermal inputs.
# reject invalid timing, non-finite required inputs, relation closure errors, and excessive gain from lagged cross-ring optical heating.
def realize(cfg: "Config", batch: int = 1, seeds: int | np.ndarray | dict = 0, grid: dict | None = None, *,
            uncertainty: str | None = None, variation: str | None = None,
            thermal_hook: Any = "auto") -> PlantParams:

    B = int(batch)
    if B < 1:
        raise RealizeError("batch must be >= 1")
    N, L = cfg.helper_ring_count, cfg.helper_line_count
    uncertainty_mode = uncertainty or cfg.helper_device_value("experiment.uncertainty", "sample")
    variation_mode = variation or cfg.helper_device_value("experiment.variation", "sample")
    if uncertainty_mode not in ("nominal", "sample", "lhs"):
        raise RealizeError(f"uncertainty mode {uncertainty_mode!r} must be nominal, sample or lhs")
    if variation_mode not in ("off", "sample"):
        raise RealizeError(f"variation mode {variation_mode!r} must be off or sample")
    element_seeds = _assembly_device_seeds(seeds, B, cfg)          # {"device": (B,), "uncertainty": (B,)} int64
    layout = _assembly_device_layout(cfg, N, L)
    diagnostics: dict[str, Any] = {"uncertainty_mode": uncertainty_mode, "variation_mode": variation_mode,
                            "defaults_used": [], "clipped": {}}

    # 0. expand config-unit values to world, ring, or line arrays
    leaf_arrays: dict[str, np.ndarray] = {}
    # per-element values of table leaves (a hypothesis may set them per world) - only the geometry Jacobians are read (by _apply_geometry)
    tables: dict[str, list] = {}
    for path, leaf in cfg.leaves.items():
        key = schema.SCHEMA.get(path)
        if key is None or leaf.helper_needs_relation:
            continue
        if key.type == "float" and key.level in ("die", "ring", "line"):
            leaf_arrays[path] = _helper_broadcast_device_input(leaf.value, key.level, B, N, L, path)
        elif key.type == "table" and path.startswith("ring.geometry.jacobian"):
            tables[path] = [leaf.value] * B
    switches: dict[str, np.ndarray] = {}                 # per-world enum switches as (B, 1) int codes
    for k in schema.SCHEMA.values():
        if k.per_world:
            switches[k.path] = np.full((B, 1), schema.helper_enum_code(k.path, cfg.helper_device_value(k.path)), dtype=np.int64)
    provenance = {p: lf.provenance for p, lf in cfg.leaves.items()}
    world_evidence: dict[str, np.ndarray] = {}

    # 1. draw shared model uncertainty once per world
    world: dict[str, np.ndarray] = {}
    world_choices: dict[str, tuple] = {}
    names = sorted(cfg.uncertainty)
    lhs_columns: dict[str, np.ndarray] = {}
    if uncertainty_mode == "lhs" and names:
        lhs_columns = assembly_latin_hypercube_columns(names, B, int(element_seeds["uncertainty"][0]))
    for name in names:
        entry = cfg.uncertainty[name]
        if entry.fields.get("kind") == "hypothesis" and entry.helper_leader_name is not None:
            continue                        # derive this label from its leader below
        if entry.fields.get("kind") == "hypothesis":
            # each world choice selects leaf alternatives or switch values.
            choice_map = _assembly_hypothesis_choices(entry)
            choices = list(choice_map)
            allowed = entry.restrict or choices
            nominal = str(entry.fields.get("nominal"))
            if entry.pinned is not None:
                choice_index = np.full(B, choices.index(str(entry.pinned)), dtype=np.int64)
            elif uncertainty_mode == "nominal":
                nominal_choice_or_value = nominal if nominal in allowed else allowed[0]
                choice_index = np.full(B, choices.index(nominal_choice_or_value), dtype=np.int64)
            else:
                # choice names are strings (config._assembly_hypothesis_choices) - YAML may give weight keys as numbers (160 - 0.7)
                weight_by_choice = {str(k): v for k, v in (entry.fields.get("weights") or {}).items()}
                weights = np.array([float(weight_by_choice.get(c, 1.0)) if c in allowed else 0.0 for c in choices])
                if weights.sum() <= 0:
                    raise RealizeError(f"uncertainty.{name}: weights sum to zero")
                cdf = np.cumsum(weights / weights.sum())
                u = _helper_uncertainty_uniforms(name, uncertainty_mode, element_seeds["uncertainty"], lhs_columns)
                choice_index = np.minimum(np.searchsorted(cdf, u, side="right"),
                                          len(choices) - 1).astype(np.int64)
            world[name] = choice_index
            world_choices[name] = tuple(choices)
            override_paths = set(entry.fields.get("_override_paths", []))
            for choice_number, c in enumerate(choices):
                mask = choice_index == choice_number
                if not mask.any():
                    continue
                for p, a in choice_map[c].items():
                    if p in override_paths:
                        continue
                    key = schema.SCHEMA.get(p)
                    if key is not None and not key.physical:
                        switches[p][mask, 0] = schema.helper_enum_code(p, a)
                        continue
                    if isinstance(a, str):
                        alternative = cfg.packing_input_alternative(p, a)
                    else:
                        alternative = packing_hypothesis_input(a, entry)
                    selected_value, alt_provenance = alternative["value"], alternative["provenance"]
                    if key.type == "table":
                        for b in np.nonzero(mask)[0]:
                            tables.setdefault(p, [cfg.helper_device_value(p)] * B)[b] = selected_value
                        continue
                    if p not in leaf_arrays:
                        raise RealizeError(f"uncertainty.{name}: {p} is not a realizable numeric leaf")
                    leaf_arrays[p][mask] = _helper_broadcast_device_input(selected_value, key.level, int(mask.sum()), N, L, p)
                    # Only a world's own evidence can determine which of its redundant physical inputs to replace.
                    if p not in world_evidence:
                        world_evidence[p] = np.full(B, provenance[p], dtype=object)
                    world_evidence[p][mask] = alt_provenance
        else:
            # each numeric world draw replaces, scales, or offsets its target.
            mode = entry.fields.get("mode", "absolute")
            if entry.pinned == "override":
                continue
            if entry.pinned == "nominal" or (entry.pinned is None and uncertainty_mode == "nominal"):
                nominal_choice_or_value = _helper_nominal_draw(entry, mode)
                if nominal_choice_or_value is None:   # keep the base value when no absolute nominal is supplied
                    world[name] = (leaf_arrays[entry.fields.get("target")][:, 0].copy() if entry.fields.get("target") in leaf_arrays
                                   else np.full(B, np.nan))
                    continue
                x = np.full(B, nominal_choice_or_value)
            elif entry.pinned is not None:
                x = np.full(B, float(entry.pinned))
            else:
                u = _helper_uncertainty_uniforms(name, uncertainty_mode, element_seeds["uncertainty"], lhs_columns)
                x = helper_uncertainty_quantile(entry.fields, entry.fields.get("kind"), u)
            world[name] = x
            if entry.fields.get("target") is not None:
                if entry.fields.get("target") not in leaf_arrays:
                    raise RealizeError(f"uncertainty.{name}: target {entry.fields.get("target")} is not a realizable numeric leaf")
                if mode == "absolute":
                    leaf_arrays[entry.fields.get("target")][...] = x[:, None]
                elif mode == "scale":
                    leaf_arrays[entry.fields.get("target")] *= x[:, None]
                else:
                    leaf_arrays[entry.fields.get("target")] += x[:, None]
    # assign labels from the joint hypothesis choices already drawn.
    # for example, the calibration fit couples extinction mechanism and coupling regime.
    for name in names:
        entry = cfg.uncertainty[name]
        if entry.fields.get("kind") != "hypothesis" or entry.helper_leader_name is None:
            continue
        choices = list(_assembly_hypothesis_choices(entry))
        leader_choices = world_choices[entry.helper_leader_name]
        choice_index = np.array([choices.index(entry.helper_label_for_choice(leader_choices[i])) for i in world[entry.helper_leader_name]],
                                dtype=np.int64)
        if entry.pinned is not None and np.any(choice_index != choices.index(str(entry.pinned))):
            raise RealizeError(f"uncertainty.{name} is pinned to {entry.pinned!r} but uncertainty.{entry.helper_leader_name} "
                               f"drew a choice that implies another label")
        world[name] = choice_index
        world_choices[name] = tuple(choices)

    # 2. sweep grid
    for p, si_values in (grid or {}).items():
        if p not in leaf_arrays:
            raise RealizeError(f"grid: {p} is not a realizable numeric leaf")
        v = np.asarray(si_values, dtype=float).reshape(-1)
        if v.shape[0] != B:
            raise RealizeError(f"grid: {p} needs {B} values, got {v.shape[0]}")
        leaf_arrays[p][...] = v[:, None]
        provenance[p] = "override"
        world_evidence.pop(p, None)

    # 3. draw geometry errors, then path-specific device variation
    nominal_arrays = None
    geometry_dln_kappa2: dict[str, np.ndarray] = {}
    if variation_mode == "sample":
        if cfg.geometry:
            # the nominal-geometry device of every world (after the uncertainty and the grid, before any device draw) - its relation solve gives the mask radius, the order and the per-pass couplings the anchors mean
            nominal_arrays = {p: a.copy() for p, a in leaf_arrays.items()}
        geometry_dln_kappa2 = _apply_geometry(cfg, leaf_arrays, tables, element_seeds["device"], layout, B, N,
            diagnostics)
        _apply_variation(cfg, leaf_arrays, element_seeds["device"], layout, B, N, L, diagnostics)

    # 4. convert sampled values to SI
    grid_frequencies_hz, directions = assembly_line_frequencies_hz(cfg)
    grid_wavelengths_m = C0 / grid_frequencies_hz
    line_wavelengths_m = np.tile(grid_wavelengths_m[layout.ring_to_line][None, :], (B,
        1))   # (B, N) m - wavelength of each ring's line
    si_values, given = _assembly_si_inputs(cfg, leaf_arrays, line_wavelengths_m)

    # 5. solve the physical relations using the sampled inputs
    latency_scale = world.get("timing.latency_scale")
    latency_scale = np.ones((B, 1)) if latency_scale is None else np.asarray(latency_scale, float).reshape(B, 1)
    relation_options = dict(tolerance={r: float(d["tolerance_rel"]) for r, d in cfg.relations_cfg.items()
                                  if "tolerance_rel" in d},
                       dt=float(cfg.helper_value_in_si("sim.dt_plant_s")), latency_scale=latency_scale)
    # The common solver uses this label when the evidence for a parameter agrees across worlds.
    provenance.update({path: str(labels[0]) for path, labels in world_evidence.items()})
    ctx = relations.RelationContext(vals=si_values, given=given, prov=provenance, **relation_options)
    if nominal_arrays is not None:
        # the device's own R4 anchor members (after a path-keyed device draw of q_loaded, say) with the nominal geometry - a coupler spread drawn on an anchor stays a coupler spread
        for p in (relations.P_QL, relations.P_QT, relations.P_QD, relations.P_XD):
            if p in leaf_arrays:
                nominal_arrays[p] = leaf_arrays[p]
        nominal_si_values, nominal_given = _assembly_si_inputs(cfg, nominal_arrays, line_wavelengths_m)
        nominal_ctx = relations.RelationContext(vals=nominal_si_values, given=nominal_given,
                                                prov=dict(provenance), **relation_options)
        solver_world_relations(nominal_ctx, world_evidence)
        nominal_solved = nominal_ctx.vals
        ctx.radius_hold = np.broadcast_to(np.asarray(nominal_solved[relations.P_RADIUS], float), (B, N)).copy()
        ctx.order_hold = np.broadcast_to(np.asarray(nominal_solved[relations.P_ORDER]), (B, N)).copy()
        ctx.coupling_anchor = {
            "kappa2_through": np.broadcast_to(nominal_solved["derived.optics.kappa2_through"], (B, N)).copy(),
            "kappa2_drop": np.broadcast_to(nominal_solved["derived.optics.kappa2_drop"], (B, N)).copy(),
            "alpha_i_per_m": np.broadcast_to(nominal_solved["derived.optics.alpha_i_per_m"], (B, N)).copy(),
            "dln_kappa2_through": geometry_dln_kappa2["derived.geometry.dln_kappa2_through"],
            "dln_kappa2_drop": geometry_dln_kappa2["derived.geometry.dln_kappa2_drop"]}
        for t, a in geometry_dln_kappa2.items():
            si_values[t] = a
            ctx.derivations[t] = relations.Derivation(
                t, "variation.geometry", ("ring.geometry.jacobian", "ring.geometry.jacobian_coupling",
                                          "ring.optics.dln_kappa2_through_dlambda_per_nm"
                                          if t.endswith("through") else "ring.optics.dln_kappa2_drop_dlambda_per_nm"),
                "sum_k J_k dg_k + D d lambda_res: d ln K^2 of the device's coupler at its cold resonance",
                formula_tex=(r"\Delta\ln\kappa_%s^2 = \sum_k J_k\,\Delta g_k + D\,\Delta\lambda_{r0}"
                             % ("t" if t.endswith("through") else "d")))
        for p in ("derived.optics.kappa2_through", "derived.optics.kappa2_drop"):
            si_values[p.replace("derived.optics.", "derived.geometry.nominal_")] = ctx.coupling_anchor[
                p.rsplit(".", 1)[1]]
    _assembly_wavelength_derivations(cfg, ctx)
    individual_solutions = solver_world_relations(ctx, world_evidence)
    si_values = ctx.vals
    residuals = relations.validation_relation_residuals(si_values)
    diagnostics["relation_residuals"] = residuals
    diagnostics["relation_notes"] = dict(ctx.notes)
    if individual_solutions:
        diagnostics["relation_notes_by_world"] = [one.notes for one in individual_solutions]

    # 6a. build optics and thermal parameter groups
    # return the SI value or a shaped default and record why the default was used.
    # raise an error when the value is absent and no default is provided.
    def optional(p, shape_like=None, default=None, what="0"):
        if p in si_values:
            return np.asarray(si_values[p], dtype=float)
        if default is None:
            raise RealizeError(f"{p} is required")
        diagnostics["defaults_used"].append(f"{p}: absent -> {what}")
        return np.full(shape_like, default, dtype=float)

    BN, B1, BL = (B, N), (B, 1), (B, L)                   # per-ring, per-die and per-line shapes

    # `x` as a new (B, N) float array.
    def per_ring(x):
        return np.broadcast_to(np.asarray(x, float), BN).copy()

    # `x` as a new (B, 1) float array.
    def per_die(x):
        x = np.asarray(x, float)
        return np.broadcast_to(x.reshape(x.shape[0], 1) if x.ndim == 2 and x.shape[1] == 1 else x, B1).copy()

    s0 = per_ring(si_values[relations.P_S0])
    beta = per_die(si_values["derived.thermal.beta_eff_per_k"])
    t0 = per_die(si_values[relations.P_T0])
    q_l = per_ring(si_values[relations.P_QL])
    lam_res = per_ring(si_values["derived.optics.lambda_res_cold_m"])
    optics = OpticsParams(
        lambda_line_m=per_ring(line_wavelengths_m), lambda_res_cold_m=lam_res,
        resonance_offset_m=per_ring(si_values[relations.P_OFFSET]),
        t_ref_k=per_die(si_values[relations.P_OFFSET_T]),
        bias_ref_v=per_die(optional("ring.optics.resonance_offset_ref_bias_v", B1, 0.0, "0 V")),
        radius_m=per_ring(si_values[relations.P_RADIUS]), length_m=per_ring(si_values["derived.optics.length_m"]),
        n_eff=per_ring(si_values["derived.optics.n_eff_phase"]), n_eff_configured=per_ring(si_values[relations.P_NEFF]),
        n_g=per_ring(si_values[relations.P_NG]),
        dn_g_dlambda_per_m=per_ring(optional("ring.optics.dn_g_dlambda_per_nm", BN, 0.0)),
        order=np.broadcast_to(si_values[relations.P_ORDER], BN).astype(np.int64).copy(),
        fsr_hz=per_ring(si_values["derived.optics.fsr_hz"]),
        round_trip_time_s=per_ring(si_values["derived.optics.round_trip_time_s"]), q_loaded=q_l,
        q_intrinsic=per_ring(si_values[relations.P_QI]), q_through=per_ring(si_values[relations.P_QT]),
        q_drop=per_ring(si_values[relations.P_QD]),
        kappa2_through=per_ring(si_values["derived.optics.kappa2_through"]),
        kappa2_drop=per_ring(si_values["derived.optics.kappa2_drop"]),
        round_trip_amplitude=per_ring(si_values["derived.optics.round_trip_amplitude"]),
        alpha_i_per_m=per_ring(si_values["derived.optics.alpha_i_per_m"]),
        alpha_heat_per_m=per_ring(si_values["derived.optics.alpha_heat_per_m"]),
        heat_fraction=per_ring(si_values[relations.P_ETA]) if relations.P_ETA in si_values else per_ring(
            si_values["derived.optics.alpha_heat_per_m"] / si_values["derived.optics.alpha_i_per_m"]),
        dln_kappa2_through_dlambda_per_m=per_ring(optional("ring.optics.dln_kappa2_through_dlambda_per_nm", BN,
                                                           0.0)),
        dln_kappa2_drop_dlambda_per_m=per_ring(optional("ring.optics.dln_kappa2_drop_dlambda_per_nm", BN, 0.0)),
        dln_alpha_dt_ring_per_k=per_ring(optional("ring.optics.dln_alpha_dt_ring_per_k", BN, 0.0)),
        dln_alpha_dt_heater_per_k=per_ring(optional("ring.optics.dln_alpha_dt_heater_per_k", BN, 0.0)),
        dn_eff_dt_per_k=per_ring(si_values[relations.P_DNDT]),
        d2n_eff_dt2_per_k2=per_ring(si_values["derived.optics.d2n_eff_dt2_per_k2"]),
        alpha_l_per_k=per_die(si_values[relations.P_ALPHA_L]),
        alpha_l_slope_per_k2=per_die(optional(relations.P_ALPHA_L_SLOPE, B1, 0.0)),
        backscatter_splitting_hz=per_ring(optional("ring.optics.backscatter_splitting_ghz", BN, 0.0, "zero splitting when unspecified")),
        fwhm_hz=C0 / (lam_res * q_l),
        alpha_fca_per_m=per_ring(si_values[relations.P_A_FCA]) if relations.P_A_FCA in si_values else np.full(BN,
            np.nan),
        backscatter_rb=_backscatter_rb(cfg, si_values, element_seeds["device"], variation_mode, B, N),
    )
    s_lock = per_ring(si_values["derived.thermal.s_lock_m_per_k"])     # m/K - dlambda/dT at the lock temperature
    z_h = per_ring(si_values[relations.P_Z])                           # K/W - Z_heater->ring(0)
    z_ratio = per_die(si_values["ring.thermal.z_ratio_opt_heater"])
    z_opt = z_h * z_ratio                                         # K/W - Z_opt->ring(0)
    thermal_core = dict(
        dlambda_dt_s0_m_per_k=s0, dlambda_dt_beta_per_k=beta, dlambda_dt_t0_k=t0,
        t_ring_lock_k=per_ring(si_values[relations.P_TLOCK]), s_lock_m_per_k=s_lock,
        heater_efficiency_m_per_w=per_ring(si_values[relations.P_EFF]), z_heater_ring_k_per_w=z_h,
        z_ratio_opt_heater=z_ratio, z_opt_ring_k_per_w=z_opt, self_heating_gain_m_per_w=s_lock * z_opt)

    # 6b. thermal inputs and the assembly hook (owned by mrm.plant.thermal)
    interim = {}
    for p in schema.SCHEMA:
        if p.startswith("ring.thermal.") and (p.endswith("_s") or p.endswith("_frac") or p.endswith("_um")):
            if p in si_values and schema.SCHEMA[p].level != "ring":
                nm = p.rsplit(".", 1)[1]
                interim[nm[:-3] + "_m" if nm.endswith("_um") else nm] = per_die(si_values[p])   # SI names (um -> m)
    # untargeted interval/dist draws under uncertainty.thermal.* are ThermalScales factors - hypotheses there (for example thermal.family and thermal.stack) act through their per-world switches and leaves, not as scales
    scales = {n[len("thermal."):]: np.asarray(v) for n, v in world.items() if n.startswith("thermal.")
              and cfg.uncertainty[n].fields.get("target") is None and cfg.uncertainty[n].fields.get("kind") != "hypothesis"}
    family_key = schema.SCHEMA["ring.thermal.family"]
    stack_key = schema.SCHEMA["ring.thermal.stack"]
    scaling_key = schema.SCHEMA["ring.thermal.scaling_hypothesis"]
    sites = dict(cfg.helper_device_value("layout.sites") or {})
    sensor_records = list(cfg.helper_device_value("temp_sensors") or [])
    thermal_inputs = ThermalInputs(
        model="interim", rom_path=None, interim=interim, z_heater_ring_k_per_w=_freeze(z_h),
        z_opt_ring_k_per_w=_freeze(z_opt), dlambda_dt_s0_m_per_k=_freeze(s0),
        dlambda_dt_beta_per_k=_freeze(beta), dlambda_dt_t0_k=_freeze(t0),
        family=_freeze(switches["ring.thermal.family"]), family_names=family_key.enum,
        stack=_freeze(switches["ring.thermal.stack"]), stack_names=stack_key.enum, scales=scales,
        dt_s=float(cfg.helper_value_in_si("sim.dt_plant_s")),
        scaling_hypothesis=tuple(scaling_key.enum[int(c)] for c in switches[scaling_key.path][:, 0]),
        sites_um=sites, temp_sensors=sensor_records, ring_pitch_um=cfg.helper_device_value("layout.ring_pitch_um"))
    system = None
    thermal_module = None
    if thermal_hook == "auto":
        try:
            from mrm.plant import thermal as thermal_module  # optional at import
        except ImportError:
            thermal_module = None
        if thermal_module is not None and not hasattr(thermal_module, "assembly_thermal_system"):
            thermal_module = None
    elif thermal_hook is not None:
        thermal_module = thermal_hook            # a module-like object exposing the same API (tests)
    if thermal_module is not None:
        system = _assemble_thermal(thermal_module, cfg, thermal_inputs, si_values, N)
    diagnostics["thermal_hook"] = getattr(thermal_module, "__name__", None) if thermal_module is not None else None
    thermal = ThermalParams(**thermal_core, system=system, inputs=thermal_inputs)

    # 6c. remaining groups
    junction = _junction(si_values, optional, per_ring, per_die, BN, B1)
    heater = _heater(cfg, si_values, switches, optional, per_ring, per_die, BN, B1, element_seeds["device"], variation_mode)
    timing = _timing(cfg, si_values, latency_scale, diagnostics)
    bias = BiasDacParams(
        bits=int(cfg.helper_device_value("ring.bias_dac.bits")), v_min_v=per_die(si_values["ring.bias_dac.v_min_v"]),
        v_max_v=per_die(si_values["ring.bias_dac.v_max_v"]),
        update_period_ticks=_period_ticks(cfg, "ring.bias_dac.update_rate_hz", default=1),
        slew_v_per_s=per_die(optional("ring.bias_dac.slew_v_per_s", B1, np.inf, "inf (unlimited)")),
        settle_tau_s=per_die(optional("ring.bias_dac.settle_tau_s", B1, 0.0, "0 (no filter)")),
        noise_rms_codes=per_die(optional("ring.bias_dac.noise_rms_codes", B1, 0.0)))
    if np.any(bias.v_max_v <= bias.v_min_v):
        raise RealizeError("ring.bias_dac: v_max_v must exceed v_min_v")
    monitor = _monitor(cfg, si_values, timing, optional, per_ring, per_die, BN, B1, variation_mode)
    temp_sensors = _temp_sensors(cfg, layout, element_seeds["device"], latency_scale, B, timing.dt_s, variation_mode)
    datapath_default = "nan (mrm.plant.datapath default)"
    datapath = DatapathParams(
        bitrate_hz=per_die(optional("datapath.bitrate_gbps", B1, np.nan, "nan (absent)")),
        bitstat_window_bits=int(cfg.helper_device_value("datapath.bitstat_window_bits") or 0),
        error_count_period_ticks=_period_ticks(cfg, "datapath.error_count_period_s", default=0, rate=False),
        transition_density=per_die(optional("datapath.transition_density", B1, np.nan, "nan (absent)")),
        driver_output_resistance_ohm=per_die(optional("driver.output_resistance_ohm", B1, np.nan, "nan (absent)")),
        driver_static_power_w=per_die(optional("driver.static_power_mw", B1, 0.0)),
        driver_energy_per_transition_j=per_die(optional("driver.energy_per_transition_fj", B1, 0.0)),
        swing_pp_v=per_ring(optional("driver.swing_pp_v", BN, np.nan, "nan (absent)")),
        level_convention=switches["driver.level_convention"].copy(),
        rx_sensitivity_oma_w=per_ring(optional("datapath.rx_sensitivity_oma_dbm", BN, np.nan, datapath_default)),
        ber_ref=per_die(optional("datapath.ber_ref", B1, np.nan, datapath_default)),
        link_transmission=per_die(np.exp(-optional("datapath.link_loss_db", B1, np.nan, datapath_default))),
        ber_floor=per_die(optional("datapath.ber_floor", B1, np.nan, datapath_default)),
        bitstat_bw_hz=per_die(optional("datapath.bitstat_bw_ghz", B1, np.nan, datapath_default)),
        bitstat_noise_a_per_rt_hz=per_die(optional("datapath.bitstat_noise_pa_per_rt_hz", B1, np.nan,
                                                   "nan (the monitor TIA density)")))
    line_power_w = np.broadcast_to(np.asarray(si_values["laser.power_per_line_dbm"], float),
        BL).copy()   # W (SI of dBm)
    actual_frequencies_hz = grid_frequencies_hz[None,
        :] + np.broadcast_to(np.asarray(optional("laser.line_offset_ghz", BL, 0.0), float), BL)
    laser = LaserParams(
        line_freq_hz=actual_frequencies_hz, line_freq_grid_hz=grid_frequencies_hz, power_w=line_power_w,
        input_transmission=per_die(np.exp(-np.asarray(si_values["optical_path.chip_input_loss_db"], float))),
        bus_loss_per_m=per_die(optional("optical_path.bus_loss_db_per_mm", B1, 0.0)),
        rin_per_hz=per_die(optional("laser.rin_db_per_hz", B1, 0.0)),
        linewidth_hz=per_die(optional("laser.linewidth_mhz", B1, 0.0)),
        direction=directions, **_assembly_line_metadata(cfg, L))
    flags = FidelityFlags(
        self_heating=1,
        thermo_optic_order=2,
        thermal_model=0, junction_model=0,
        backscatter=int(np.any(optics.backscatter_splitting_hz)),
        shot_noise=1,
        pattern_noise=schema.helper_enum_code("fidelity.pattern_noise", cfg.helper_device_value("fidelity.pattern_noise")),
        data_modulation=0,
        heater_anchor=1)

    # 7a. check required finite inputs and each driver law's full scale
    _validation_finite_device_inputs(optics, thermal, heater, laser, junction)

    # 7b. check the numerical cross-ring lag and physical relation closure
    lag = _selfheat_lag_gain(cfg, optics, thermal, laser, layout, timing.dt_s, system, thermal_module)
    diagnostics["selfheat_lag_gain"] = lag
    if lag is not None and not lag < SELFHEAT_LAG_GAIN_MAX:
        raise RealizeError(f"self-heating: the lagged cross-ring optical heating has a per-substep gain of {lag:.3g} "
                           f">= {SELFHEAT_LAG_GAIN_MAX} at dt = {timing.dt_s:g} s; reduce sim.dt_plant_s")
    bad = {k: v for k, v in residuals.items() if not v <= 1e-12}      # nan (a non-finite input) fails too
    if bad:
        raise RealizeError(f"relations do not close to 1e-12 after realize(): {bad}")

    frozen_world = {k: _freeze(np.asarray(v)) for k, v in world.items()}
    frozen_values = {k: _freeze(np.asarray(v)) if isinstance(v, np.ndarray) else v for k, v in si_values.items()}
    frozen_values.update({f"switch.{k}": _freeze(v) for k, v in switches.items()})
    return PlantParams(
        batch=B, n_rings=N, n_lines=L, optics=optics, thermal=thermal, junction=junction, heater=heater,
        bias_dac=bias, monitor=monitor, temp_sensors=temp_sensors, datapath=datapath, laser=laser, layout=layout,
        timing=timing, flags=flags, world=frozen_world, world_choices=world_choices,
        seeds={k: _freeze(v) for k, v in element_seeds.items()}, config_hash=cfg.helper_device_fingerprint(), values=frozen_values,
        derivations=dict(ctx.derivations), diagnostics=diagnostics, thermal_inputs=thermal_inputs,
        derivations_by_world=tuple(one.derivations for one in individual_solutions))
