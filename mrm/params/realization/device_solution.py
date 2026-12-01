# Apply fabrication spread and solve the independent thermal, optical and electrical relations for each device.
from __future__ import annotations

import numpy as np

from mrm.params import relations
from mrm.params.config import Config
from mrm.params.realization.checks import _assembly_si_inputs
from mrm.params.realization.fabrication import _assembly_leaf_variation
from mrm.params.realization.geometry import _assembly_geometry_variation
from mrm.params.realization.layout import _assembly_wavelength_derivations
from mrm.params.realization.properties import LayoutParams
from mrm.params.realization.relation_worlds import solver_world_relations
from mrm.params.realization.sampled_inputs import SampledInputs


# Hold mask geometry and nominal coupler strengths while applying the dimensional errors of the manufactured device.
def _assembly_nominal_anchors(
    cfg: Config,  # cfg = preset (declared units) - selected device and the geometry sensitivities it uses - type Config
    ctx: relations.RelationContext,  # ctx = design (SI units) - relation inputs for the manufactured devices - type RelationContext
    samples: SampledInputs,  # samples = devices (declared units) - fabricated independent values and their evidence - type SampledInputs
    nominal_arrays: dict,  # nominal_arrays = inputs (declared units) - values captured before drawing local device errors - type dict
    line_wavelengths_m: np.ndarray,  # line_wavelengths_m = wavelengths (m) - assigned nominal line, shape (worlds, rings) where worlds counts devices and rings counts resonators - type np.ndarray
    coupling_changes: dict,  # coupling_changes = changes (1) - log power-coupling changes per world and ring, for the through and drop couplers - type dict
) -> (
    None  # return = None - install the nominal radii, orders and coupler anchors on the manufactured relation system - type None
):
    # A separate draw on an independent Q or coupling fraction belongs to the manufactured coupler's starting point.
    for path in (relations.P_QL, relations.P_QT, relations.P_QD, relations.P_XD):
        # A Q supplied by the relations has no independent draw to carry into this solve.
        if path in samples.values:
            nominal_arrays[path] = samples.values[path]
    values, given = _assembly_si_inputs(cfg, nominal_arrays, line_wavelengths_m)
    nominal = relations.RelationContext(vals=values, given=given, prov=dict(ctx.prov), tolerance=ctx.tolerance,
                                        dt=ctx.dt, latency_scale=ctx.latency_scale)
    solver_world_relations(nominal, samples.world_evidence)
    # Fabrication perturbs waveguide properties around this mask radius and integer mode order.
    shape = line_wavelengths_m.shape
    ctx.radius_hold = np.broadcast_to(nominal.vals[relations.P_RADIUS], shape).copy()
    ctx.order_hold = np.broadcast_to(nominal.vals[relations.P_ORDER], shape).copy()
    ctx.coupling_anchor = {
        "alpha_i_per_m": np.broadcast_to(nominal.vals["derived.optics.alpha_i_per_m"], shape).copy(),
    }
    # Record the extraction tables the chosen layout actually used.
    tables = cfg.geometry.get("jacobians", ["ring.geometry.jacobian"])
    # The preset accepts a single table as one path or several as an ordered list.
    table_paths = (tables,) if isinstance(tables, str) else tuple(tables)
    # Both couplers respond to the geometry perturbation at the fabricated cold resonance.
    for side, port_letter in (("through", "t"), ("drop", "d")):
        coupling = f"kappa2_{side}"
        slope = f"dln_kappa2_{side}"
        base = np.broadcast_to(nominal.vals[f"derived.optics.{coupling}"], shape).copy()
        ctx.coupling_anchor[coupling] = base
        ctx.vals[f"derived.geometry.nominal_{coupling}"] = base
        # The geometry solver returns changes in log power coupling, dimensionless at the shifted cold resonance.
        path = f"derived.geometry.{slope}"
        ctx.coupling_anchor[slope] = ctx.vals[path] = coupling_changes[path]
        dispersion = f"ring.optics.{slope}_dlambda_per_nm"
        # With no dispersion input, wavelength shift contributes zero to the coupling correction.
        sources = (*table_paths, dispersion) if dispersion in samples.values else table_paths
        ctx.derivations[path] = relations.Derivation(
            path, "variation.geometry", sources,
            "sum of geometry slopes times dimension errors plus coupler dispersion times cold resonance shift",
            formula_tex=rf"\Delta\ln\kappa_{port_letter}^2 = \sum_k J_k\,\Delta g_k + D\,\Delta\lambda_{{r0}}",
        )


# Solve each fabricated device after sweeps and shared uncertainty have fixed its independent inputs.
def solver_manufactured_devices(
    cfg: Config,  # cfg = preset (declared units) - device constraints, geometry and numerical tolerances - type Config
    samples: SampledInputs,  # samples = devices (declared units) - chosen inputs, hypotheses, sweeps and their evidence - type SampledInputs
    layout: LayoutParams,  # layout = layout (m) - ring positions for correlated manufacturing errors - type LayoutParams
    line_wavelengths_m: np.ndarray,  # line_wavelengths_m = wavelength (m) - assigned input line, shape (worlds, rings) where worlds counts devices and rings counts resonators - type np.ndarray
    device_seeds: np.ndarray,  # device_seeds = seeds (1) - one manufacturing seed per world, shape equal to world count - type np.ndarray
    variation_mode: str,  # variation_mode = variation (1) - sample to draw fabrication errors, off to retain nominal geometry - type str scalar
    diagnostics: dict,  # diagnostics = evidence (mixed units) - destination for dimensional draws and any clipped local variations - type dict
) -> tuple[
    relations.RelationContext,  # return[0] = solution (SI units) - solved values, sources, tolerances and delay multiplier - type RelationContext
    list[relations.RelationContext],  # return[1] = world solutions (SI units) - individual derivations when evidence differs by device - type list[RelationContext]
]:
    B, N = line_wavelengths_m.shape
    nominal_arrays = None
    coupling_changes = {}
    # Manufacturing errors act on top of the selected design and explicit sweep coordinates.
    if variation_mode == "sample":
        # A geometric perturbation needs a nominal reference to preserve mask radius, order and coupling anchors.
        if cfg.geometry:
            nominal_arrays = {path: value.copy() for path, value in samples.values.items()}
        coupling_changes = _assembly_geometry_variation(
            cfg, samples.values, samples.tables, device_seeds, layout, B, N, diagnostics)
        _assembly_leaf_variation(cfg, samples.values, device_seeds, layout, B, N, cfg.helper_line_count, diagnostics)
    values, given = _assembly_si_inputs(cfg, samples.values, line_wavelengths_m)
    # Each device has one timing multiplier. Without a specified uncertainty the nominal latencies apply.
    scale = samples.world.get("timing.latency_scale")
    # The leading world axis lets all ring and sensor latencies on one die share its multiplier.
    latency_scale = np.ones((B, 1)) if scale is None else np.asarray(scale, float).reshape(B, 1)
    tolerances = {name: float(rule["tolerance_rel"]) for name, rule in cfg.relations_cfg.items() if "tolerance_rel" in rule}
    # When labels differ the individual solver replaces these reference labels with the world's own evidence.
    evidence = dict(samples.provenance)
    evidence.update({path: str(labels[0]) for path, labels in samples.world_evidence.items()})
    ctx = relations.RelationContext(vals=values, given=given, prov=evidence, tolerance=tolerances,
                                    dt=float(cfg.helper_value_in_si("sim.dt_plant_s")), latency_scale=latency_scale)
    # Only a device with drawn dimensional errors needs the second, nominal-geometry solve.
    if nominal_arrays is not None:
        _assembly_nominal_anchors(cfg, ctx, samples, nominal_arrays, line_wavelengths_m, coupling_changes)
    _assembly_wavelength_derivations(cfg, ctx)
    solutions = solver_world_relations(ctx, samples.world_evidence)
    return (
        ctx,
        solutions,
    )
