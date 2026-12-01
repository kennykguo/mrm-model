# Map sampled manufacturing changes to optical parameters using the offline sensitivities.
from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy.special import ndtri
from scipy.stats import truncnorm

from mrm.core import rng
from mrm.params import relations, schema
from mrm.params.realization.properties import (
    LayoutParams,
    RealizeError,
    _freeze,
)
from mrm.params.realization.world_draws import (
    _helper_world_normals,
    _helper_world_uniforms,
)

# each output names a target, application rule, and sign.
# offset adds a linear change in config units.
# lnscale multiplies by an exponential.
# exp derives the log-slope from stored evaluations, or J/leaf, to keep exponential loss positive.
# kappa2 accumulates log-coupling changes for the sampled-geometry Q solve.
JACOBIAN_TARGETS = {
    "lambda_res_nm_per_nm": (relations.P_OFFSET, "offset", -1.0),       # offset = line - resonance
    "resonance_offset_nm_per_nm": (relations.P_OFFSET, "offset", 1.0),
    "n_eff_per_nm": (relations.P_NEFF, "offset", 1.0),
    "n_g_per_nm": (relations.P_NG, "offset", 1.0),
    "dlambda_dt_pm_per_k_per_nm": (relations.P_S0, "offset", 1.0),
    "ln_kappa2_through_per_nm": ("derived.geometry.dln_kappa2_through", "kappa2", 1.0),
    "ln_kappa2_drop_per_nm": ("derived.geometry.dln_kappa2_drop", "kappa2", 1.0),
    "alpha_rad_db_per_cm_per_nm": (relations.P_A_RAD, "exp", 1.0),
    "ln_alpha_rad_per_nm": (relations.P_A_RAD, "lnscale", 1.0),
}


# the stored evaluation (jacobian.evaluations.<input>.plus/minus) of an 'exp' output
_JACOBIAN_EVAL_NAME = {"alpha_rad_db_per_cm_per_nm": "alpha_rad"}


# coupler dispersion of each 'kappa2' output - the device's cold resonance moves by the lambda_res Jacobian, and the anchors hold at the cold resonance, so K^2 there also moves by d ln K^2/d lambda x d lambda_res
_KAPPA2_DISPERSION = {"derived.geometry.dln_kappa2_through": "ring.optics.dln_kappa2_through_dlambda_per_nm",
                      "derived.geometry.dln_kappa2_drop": "ring.optics.dln_kappa2_drop_dlambda_per_nm"}


# Jacobian input names -> variation.geometry dimension
_JACOBIAN_INPUT_DIMS = {"width_nm": "width", "film_nm": "thickness", "thickness_nm": "thickness", "slab_nm": "slab",
                        "gap_through_nm": "gap_through", "gap_drop_nm": "gap_drop"}


# the geometry dimensions, in the order they are drawn (only the keys are used - each dimension has its own RNG name, so the order does not change any draw)
_GEOMETRY_DIM_ORDER = {"width": 0, "thickness": 1, "slab": 2, "gap_through": 3, "gap_drop": 4}


# return a factor that turns independent ring draws into correlated draws.
# use `correlation = exp(-distance / correlation_length)` with both distances in um.
# add small diagonal jitter for the factorization.
# return None when no correlation length is set.
# apply the factor with `z @ chol.T`.
def _correlation_cholesky(layout: LayoutParams, corr_um) -> np.ndarray | None:
    if not corr_um:
        return None
    distances_um = layout.ring_distance_m * 1e6
    correlation = np.exp(-distances_um / float(corr_um))
    return np.linalg.cholesky(correlation + 1e-12 * np.eye(correlation.shape[0]))


# return log-sensitivity per geometry input for an exponential output.
# prefer stored positive plus/minus evaluations and compute their central log-difference.
# this is exact for an exponential geometry law.
# a linear secant can overstate bend-radiation sensitivity by 4.8 times for rib160 slab errors.
# without suitable evaluations, use the first-order slope `J / leaf`.
# zero coefficients stay zero.
# output rows broadcast to the target leaf.
def _jacobian_log_derivative(jac: dict, out: str, coeffs, dims_in, leaf: np.ndarray) -> np.ndarray:
    evaluations = jac.get("evaluations") if isinstance(jac.get("evaluations"), dict) else {}
    name = _JACOBIAN_EVAL_NAME.get(out)
    leaf = np.asarray(leaf, float)
    rows = []
    for coefficient, input_name in zip(coeffs, dims_in):
        coefficient = float(coefficient)
        evaluation = evaluations.get(input_name) if name else None
        plus_value = minus_value = None
        if isinstance(evaluation, dict) and isinstance(evaluation.get("plus"),
            dict) and isinstance(evaluation.get("minus"), dict):
            plus_value, minus_value, step_nm = evaluation["plus"].get(name), evaluation["minus"].get(name), evaluation.get("step_nm")
        if coefficient == 0.0:
            rows.append(np.zeros_like(leaf))
        elif plus_value is not None and minus_value is not None and step_nm and float(plus_value) > 0.0 and float(minus_value) > 0.0:
            rows.append(np.full_like(leaf, (math.log(float(plus_value)) - math.log(float(minus_value))) / (2.0 * float(step_nm))))
        else:
            if np.any(leaf <= 0.0):
                raise RealizeError(f"Jacobian output {out}: the leaf must be > 0 for the exponential law")
            rows.append(coefficient / leaf)
    return np.stack(rows)


# draw geometry errors in nm and apply their optical Jacobians in place.
# combine one shared die error with local ring errors, optionally correlated by distance.
# widening all waveguides can also close both coupling gaps.
# group worlds that share the same Jacobian table before applying its coefficients.
# add index and wavelength shifts.
# apply loss changes multiplicatively to keep exponential laws positive.
# return `(B, N)` changes in log coupling fraction for the Q solver, including dispersion at the shifted cold resonance.
# return an empty mapping when geometry variation is absent.
def _apply_geometry(cfg, leaf_arrays, tables, seeds, layout, B, N, diag) -> dict:
    geometry = cfg.geometry
    if not geometry:
        return {}
    geometry_error_nm: dict[str, np.ndarray] = {}
    for dim in _GEOMETRY_DIM_ORDER:
        spec = geometry.get(dim)
        if not spec:
            continue
        name = f"variation.geometry.{dim}"
        die_normal = _helper_world_normals(seeds, int(rng.Stream.VARIATION), name, 1, slot=0)
        ring_normal = _helper_world_normals(seeds, int(rng.Stream.VARIATION), name, N, slot=1)
        chol = _correlation_cholesky(layout, spec.get("corr_length_um"))
        if chol is not None:
            ring_normal = ring_normal @ chol.T
        geometry_error_nm[dim] = float(spec.get("die_sigma_nm", 0.0)) * die_normal + float(spec.get("ring_sigma_nm",
            0.0)) * ring_normal
    diag["geometry_draws_nm"] = {k: v.copy() for k, v in geometry_error_nm.items()}
    if geometry.get("width_closes_gaps") and "width" in geometry_error_nm:
        # coupler Jacobians hold edge-to-edge gaps fixed.
        # a common waveguide width error closes each gap by the same amount.
        # apply the total derivative d/dw-d/dgap, then add independent gap errors.
        for gap_dimension in ("gap_through", "gap_drop"):
            geometry_error_nm[gap_dimension] = geometry_error_nm.get(gap_dimension, 0.0) - geometry_error_nm["width"]
    dln_kappa2 = {t: np.zeros((B, N)) for t in _KAPPA2_DISPERSION}
    dlambda_res_nm = np.zeros((B, N))                       # geometry move of the cold resonance (nm)
    jacobian_paths = geometry.get("jacobians", ["ring.geometry.jacobian"])
    if isinstance(jacobian_paths, str):
        jacobian_paths = [jacobian_paths]
    for jacobian_path in jacobian_paths:
        per_world = tables.get(jacobian_path) or [cfg.helper_device_value(jacobian_path)] * B
        groups: dict[int, list[int]] = {}
        tables_by_id: dict[int, Any] = {}
        for b, t in enumerate(per_world):
            groups.setdefault(id(t), []).append(b)
            tables_by_id[id(t)] = t
        for table_id, world_indices in groups.items():
            jac = tables_by_id[table_id]
            if not isinstance(jac, dict) or "d" not in jac or "of" not in jac:
                raise RealizeError(f"{jacobian_path}: a Jacobian is {{d: [inputs], of: {{output: [one per input]}}}}")
            dims = []
            for input_name in jac["d"]:
                if input_name not in _JACOBIAN_INPUT_DIMS:
                    raise RealizeError(f"{jacobian_path}: unknown Jacobian input {input_name!r}; "
                                       f"known {sorted(_JACOBIAN_INPUT_DIMS)}")
                dims.append(_JACOBIAN_INPUT_DIMS[input_name])
            world_selection = np.asarray(world_indices)
            for out, coeffs in jac["of"].items():
                if out not in JACOBIAN_TARGETS:
                    raise RealizeError(f"{jacobian_path}: unknown Jacobian output {out!r}; "
                                       f"known {sorted(JACOBIAN_TARGETS)}")
                if len(coeffs) != len(dims):
                    raise RealizeError(f"{jacobian_path}.of.{out}: {len(coeffs)} coefficients for {len(dims)} inputs")
                target, application, sign = JACOBIAN_TARGETS[out]
                delta = np.zeros((len(world_indices), N))
                for c, dim in zip(coeffs, dims):
                    if dim in geometry_error_nm and c:
                        delta += float(c) * np.broadcast_to(geometry_error_nm[dim], (B, N))[world_selection]
                if not np.any(delta):
                    continue
                if application == "kappa2":
                    dln_kappa2[target][world_selection] += sign * delta
                    continue
                if out in ("lambda_res_nm_per_nm", "resonance_offset_nm_per_nm"):
                    dlambda_res_nm[world_selection] -= sign * delta    # offset = line - resonance
                if target not in leaf_arrays:
                    raise RealizeError(f"{jacobian_path}.of.{out}: target {target} is not a given input of this config "
                                       f"(it is free or absent); the geometry cannot move it")
                if leaf_arrays[target].shape[1] != N:
                    leaf_arrays[target] = np.broadcast_to(leaf_arrays[target], (B, N)).copy()
                if application == "offset":
                    leaf_arrays[target][world_selection] += sign * delta
                elif application == "lnscale":
                    leaf_arrays[target][world_selection] *= np.exp(sign * delta)
                else:                                 # 'exp' - the secant as a log-derivative (positive values)
                    log_derivatives = _jacobian_log_derivative(jac, out, coeffs, jac["d"],
                        leaf_arrays[target][world_selection])
                    log_change = np.zeros((len(world_indices), N))
                    for k, dim in enumerate(dims):
                        if dim in geometry_error_nm:
                            log_change += log_derivatives[k] * np.broadcast_to(geometry_error_nm[dim], (B,
                                N))[world_selection]
                    leaf_arrays[target][world_selection] *= np.exp(sign * log_change)
    coupling_changes = {}
    for t, disp in _KAPPA2_DISPERSION.items():
        # anchors hold at each device's cold resonance, after the geometry shift dlambda_res_nm.
        # coupler dispersion also changes K^2 at that shifted resonance.
        # phase.py evaluates K^2(lambda_line) = K^2(lambda_res)*exp(D*(lambda_line-lambda_res)).
        # this applies dispersion once at the laser wavelength.
        dispersion_per_nm = np.broadcast_to(np.asarray(leaf_arrays.get(disp, 0.0), float), (B, N))
        coupling_changes[t] = dln_kappa2[t] + dispersion_per_nm * dlambda_res_nm
    diag["geometry_dlambda_res_nm"] = dlambda_res_nm.copy()
    return coupling_changes


# apply path-specific device variation to config-unit arrays in place.
# draw a shared die component and a ring or line component from separate slots.
# offset adds the draw.
# scale multiplies by an exponential.
# `rel_sigma` uses a relative local spread.
# ring draws can be correlated by layout distance.
# when truncation is enabled, a supported single normal offset component uses exact inverse-CDF truncation.
# other cases clip to the leaf range and record the clipped fraction in diagnostics.
def _apply_variation(cfg, leaf_arrays, seeds, layout, B, N, L, diag) -> None:
    for path in sorted(cfg.variation):
        entry = cfg.variation[path].fields
        key = schema.SCHEMA.get(path)
        level = entry.get("level", key.level)
        dist = entry.get("dist", "normal")
        mode = entry.get("mode", "scale" if (dist == "lognormal" or "rel_sigma" in entry) else "offset")
        name = f"variation.{path}"
        base = leaf_arrays[path]
        if level == "ring" and base.shape[1] != N:
            base = np.broadcast_to(base, (B, N)).copy()
        if level == "line" and base.shape[1] != L:
            base = np.broadcast_to(base, (B, L)).copy()
        k = {"die": 1, "ring": N, "line": L}[level]
        sigma_die = float(entry.get("die_sigma", 0.0))
        sigma_element = float(entry.get("ring_sigma", entry.get("line_sigma", 0.0)))
        rel_sigma = float(entry.get("rel_sigma", 0.0))
        stream = int(rng.Stream.VARIATION)
        range_lo, range_hi = (cfg.leaves[path].range or (None, None)) if entry.get("truncate", True) else (None, None)
        # exact truncation is available for one spread component without ring correlation.
        single_component = ((sigma_die == 0.0) + (sigma_element == 0.0 and rel_sigma == 0.0) == 1
                  and not entry.get("corr_length_um"))
        if dist == "uniform":
            die_draw = math.sqrt(3.0) * (2.0 * _helper_world_uniforms(seeds, stream, name, 1, 0) - 1.0)
            element_draw = math.sqrt(3.0) * (2.0 * _helper_world_uniforms(seeds, stream, name, k, 1) - 1.0)
        else:
            die_uniform = _helper_world_uniforms(seeds, stream, name, 1, 0)
            element_uniform = _helper_world_uniforms(seeds, stream, name, k, 1)
            if (single_component and mode == "offset" and range_lo is not None and dist == "normal"
                    and (sigma_die == 0.0 or level == "die")):
                # exact truncation of a single normal component to the leaf range (inverse CDF)
                sigma = sigma_element if sigma_element else sigma_die
                # A fixed range represents a deterministic property regardless of the declared spread.
                if range_lo == range_hi:
                    leaf_arrays[path] = np.full_like(base, range_lo)
                    continue
                # Use the same die or local random stream as an unbounded draw of this property.
                u = element_uniform if sigma_element else die_uniform
                a = (range_lo - base) / sigma
                b = (range_hi - base) / sigma
                leaf_arrays[path] = base + sigma * truncnorm.ppf(u, a, b)
                continue
            die_draw, element_draw = ndtri(die_uniform), ndtri(element_uniform)
        if level == "ring":
            chol = _correlation_cholesky(layout, entry.get("corr_length_um"))
            if chol is not None:
                element_draw = element_draw @ chol.T
        if rel_sigma:
            new = base * (1.0 + rel_sigma * element_draw) * (np.exp(sigma_die * die_draw) if sigma_die else 1.0)
        else:
            delta = sigma_die * die_draw + sigma_element * element_draw
            if mode == "offset":
                new = base + delta
            else:
                new = base * np.exp(delta)
        if range_lo is not None:
            clipped = np.clip(new, range_lo, range_hi)
            clipped_count = int(np.count_nonzero(clipped != new))
            if clipped_count:
                diag["clipped"][path] = clipped_count / new.size
            new = clipped
        leaf_arrays[path] = new


# return complex backscatter coefficients shaped `(B, N, orders)`.
# sample independent real and imaginary normals for each device and order.
# normalize so `E[abs(beta)**2] = (splitting/2)**2` and set `rb = 2*pi*beta/FSR`.
# with variation off, beta is real and equals half the splitting.
# an unspecified splitting gives a physically unsplit ring.
def _backscatter_rb(cfg, vals, seeds, variation_mode, B: int, N: int) -> np.ndarray:
    n_orders = int(cfg.helper_device_value("ring.optics.backscatter_orders"))
    out = np.zeros((B, N, n_orders), dtype=np.complex128)
    if "ring.optics.backscatter_splitting_ghz" not in vals:
        return _freeze(out)
    half_splitting_hz = np.broadcast_to(np.asarray(vals["ring.optics.backscatter_splitting_ghz"], float), (B, N)) / 2.0
    fsr = np.broadcast_to(np.asarray(vals["derived.optics.fsr_hz"], float), (B, N))
    if variation_mode == "off":
        beta = np.repeat(half_splitting_hz[:, :, None], n_orders, axis=2).astype(np.complex128)
    else:
        stream = int(rng.Stream.VARIATION)
        real_normal = _helper_world_normals(seeds, stream, "ring.optics.backscatter", N * n_orders, 0).reshape(B, N, n_orders)
        imag_normal = _helper_world_normals(seeds, stream, "ring.optics.backscatter", N * n_orders, 1).reshape(B, N, n_orders)
        beta = half_splitting_hz[:, :, None] * (real_normal + 1j * imag_normal) / math.sqrt(2.0)
    out[...] = 2.0 * math.pi * beta / fsr[:, :, None]
    return _freeze(out)
