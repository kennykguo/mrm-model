# Map sampled manufacturing changes to optical parameters using the offline sensitivities.
from __future__ import annotations

import math
from typing import Any

import numpy as np

from mrm.core import rng
from mrm.params import relations
from mrm.params.config import Config
from mrm.params.realization.properties import (
    LayoutParams,
    RealizeError,
)
from mrm.params.realization.fabrication import _assembly_ring_correlation_factor
from mrm.params.realization.world_draws import _helper_world_normals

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


# return log-sensitivity per geometry input for an exponential output.
# prefer stored positive plus/minus evaluations and compute their central log-difference.
# this is exact for an exponential geometry law.
# a linear secant can overstate bend-radiation sensitivity by 4.8 times for rib160 slab errors.
# without suitable evaluations, use the first-order slope `J / leaf`.
# zero coefficients stay zero.
# output rows broadcast to the target leaf.
def _helper_log_loss_sensitivities(
    jac: dict,  # jac = table (declared units) - optical sensitivities and optional pairs of finite-difference evaluations - type dict
    out: str,  # out = quantity (1) - optical response whose logarithmic slope is needed - type str scalar
    coeffs: list[float],  # coeffs = slopes (output units per nm) - linear derivatives in the table’s geometry-input order - type list[float]
    dims_in: list[str],  # dims_in = dimensions (1) - geometry input associated with each derivative - type list[str]
    leaf: np.ndarray,  # leaf = base (output units) - nominal value of the loss, shape (worlds, rings) where worlds counts selected devices and rings counts resonators - type np.ndarray
) -> (
    np.ndarray  # return = slopes (1/nm) - derivative of log loss at fixed other dimensions, shape (inputs, worlds, rings) where inputs counts geometry dimensions, worlds counts devices and rings counts resonators - type np.ndarray
):
    # Older extraction tables contain linear slopes alone. Use stored evaluations when available.
    evaluations = jac.get("evaluations") if isinstance(jac.get("evaluations"), dict) else {}
    name = _JACOBIAN_EVAL_NAME.get(out)
    leaf = np.asarray(leaf, float)
    rows = []
    # Each row corresponds to changing one geometric dimension while holding the others fixed.
    for coefficient, input_name in zip(coeffs, dims_in):
        coefficient = float(coefficient)
        # The output-to-evaluation mapping identifies the stored positive physical loss.
        evaluation = evaluations.get(input_name) if name else None
        plus_value = minus_value = None
        # A central difference needs evaluations on both sides of the reference dimension.
        if isinstance(evaluation, dict) and isinstance(evaluation.get("plus"),
            dict) and isinstance(evaluation.get("minus"), dict):
            plus_value, minus_value, step_nm = evaluation["plus"].get(name), evaluation["minus"].get(name), evaluation.get("step_nm")
        # A zero listed sensitivity contributes no change from this dimension.
        if coefficient == 0.0:
            rows.append(np.zeros_like(leaf))
        # Positive evaluations at equal offsets give the slope of log loss without assuming a linear loss law.
        elif plus_value is not None and minus_value is not None and step_nm and float(plus_value) > 0.0 and float(minus_value) > 0.0:
            # The log ratio is the difference in log loss across a distance of two geometry steps.
            rows.append(np.full_like(leaf, (math.log(float(plus_value)) - math.log(float(minus_value))) / (2.0 * float(step_nm))))
        else:
            # Taking the logarithm or dividing by its reference value requires positive loss.
            if np.any(leaf <= 0.0):
                raise RealizeError(f"Jacobian output {out}: the leaf must be > 0 for the exponential law")
            # The derivative of log loss is the linear loss derivative divided by the reference loss.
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
def _assembly_geometry_variation(
    cfg: Config,  # cfg = device (declared units) - validated device defining the variation or splitting - type Config
    leaf_arrays: dict[str, np.ndarray],  # leaf_arrays = fields (declared units) - writable inputs in preset units, each with shape (worlds, elements) where worlds counts devices and elements counts rings, lines or one die - type dict[str, np.ndarray]
    tables: dict[str, list],  # tables = tables (declared units) - geometry sensitivities for each preset path and world - type dict[str, list]
    seeds: np.ndarray,  # seeds = seeds (1) - manufacturing seed for each device, shape equal to world count - type np.ndarray
    layout: LayoutParams,  # layout = layout (m) - positions and center distances of the rings on one die - type LayoutParams
    B: int,  # B = worlds (1) - number of simulated devices - type int scalar
    N: int,  # N = rings (1) - number of resonators per device - type int scalar
    diag: dict,  # diag = record (mixed units) - destination for raw dimensional errors and net cold wavelength shifts in nm - type dict
) -> (
    dict  # return = coupling (1) - changes in log power coupling per world and ring after applying geometry to the input arrays - type dict
):
    geometry = cfg.geometry
    # A device without dimensional spreads retains its original optics and coupling anchors.
    if not geometry:
        return {}
    geometry_error_nm: dict[str, np.ndarray] = {}
    # Draw each specified width, thickness or gap error from its own random stream.
    for dim in _GEOMETRY_DIM_ORDER:
        spec = geometry.get(dim)
        # An unspecified dimension has zero spread.
        if not spec:
            continue
        name = f"variation.geometry.{dim}"
        die_normal = _helper_world_normals(seeds, int(rng.Stream.VARIATION), name, 1, slot=0)
        ring_normal = _helper_world_normals(seeds, int(rng.Stream.VARIATION), name, N, slot=1)
        chol = _assembly_ring_correlation_factor(layout, spec.get("corr_length_um"))
        # Spatial correlation mixes only local errors. The die error is already common to every ring.
        if chol is not None:
            # The lower factor acts on column vectors, so right multiplication of a world row uses its transpose.
            ring_normal = ring_normal @ chol.T
        # The two RMS spreads scale independent unit-normal errors into nanometres before addition.
        geometry_error_nm[dim] = float(spec.get("die_sigma_nm", 0.0)) * die_normal + float(spec.get("ring_sigma_nm",
            0.0)) * ring_normal
    diag["geometry_draws_nm"] = {k: v.copy() for k, v in geometry_error_nm.items()}
    # When center lines stay fixed, a width increase reduces the physical edge gaps.
    if geometry.get("width_closes_gaps") and "width" in geometry_error_nm:
        # coupler Jacobians hold edge-to-edge gaps fixed.
        # a common waveguide width error closes each gap by the same amount.
        # apply the total derivative d/dw-d/dgap, then add independent gap errors.
        for gap_dimension in ("gap_through", "gap_drop"):
            # Subtract the width increase from the independent edge-gap error in nanometres.
            geometry_error_nm[gap_dimension] = geometry_error_nm.get(gap_dimension, 0.0) - geometry_error_nm["width"]
    dln_kappa2 = {t: np.zeros((B, N)) for t in _KAPPA2_DISPERSION}
    dlambda_res_nm = np.zeros((B, N))                       # geometry move of the cold resonance (nm)
    jacobian_paths = geometry.get("jacobians", ["ring.geometry.jacobian"])
    # A single table path has the same meaning as a one-entry list.
    if isinstance(jacobian_paths, str):
        jacobian_paths = [jacobian_paths]
    # Separate extraction tables can contribute different sensitivities to the same device.
    for jacobian_path in jacobian_paths:
        # A world hypothesis can replace a table. Otherwise all devices use the preset table.
        per_world = tables.get(jacobian_path) or [cfg.helper_device_value(jacobian_path)] * B
        groups: dict[int, list[int]] = {}
        tables_by_id: dict[int, Any] = {}
        # Worlds sharing one table can apply its derivatives together.
        for b, t in enumerate(per_world):
            groups.setdefault(id(t), []).append(b)
            tables_by_id[id(t)] = t
        # Only the selected worlds receive this particular geometry response.
        for table_id, world_indices in groups.items():
            jac = tables_by_id[table_id]
            # Both ordered input dimensions and the corresponding output derivatives are required.
            if not isinstance(jac, dict) or "d" not in jac or "of" not in jac:
                raise RealizeError(f"{jacobian_path}: a Jacobian is {{d: [inputs], of: {{output: [one per input]}}}}")
            dims = []
            # Convert each named solver input to the dimension sampled in the preset.
            for input_name in jac["d"]:
                # An unknown input has no corresponding geometric error to apply.
                if input_name not in _JACOBIAN_INPUT_DIMS:
                    raise RealizeError(f"{jacobian_path}: unknown Jacobian input {input_name!r}; "
                                       f"known {sorted(_JACOBIAN_INPUT_DIMS)}")
                dims.append(_JACOBIAN_INPUT_DIMS[input_name])
            world_selection = np.asarray(world_indices)
            # Each table output changes one optical property or one of the two coupling anchors.
            for out, coeffs in jac["of"].items():
                # An unknown output has no defined optical parameter or sign convention.
                if out not in JACOBIAN_TARGETS:
                    raise RealizeError(f"{jacobian_path}: unknown Jacobian output {out!r}; "
                                       f"known {sorted(JACOBIAN_TARGETS)}")
                # Every sampled dimension must pair with exactly one derivative including a zero slope.
                if len(coeffs) != len(dims):
                    raise RealizeError(f"{jacobian_path}.of.{out}: {len(coeffs)} coefficients for {len(dims)} inputs")
                target, application, sign = JACOBIAN_TARGETS[out]
                delta = np.zeros((len(world_indices), N))
                # The first-order optical shift is the sum of the sensitivity times the drawn error for each dimension.
                for c, dim in zip(coeffs, dims):
                    # An absent error or a zero slope contributes zero to this output.
                    if dim in geometry_error_nm and c:
                        # The common die error can apply to every ring. Apply this table only to its chosen worlds.
                        delta += float(c) * np.broadcast_to(geometry_error_nm[dim], (B, N))[world_selection]
                # Linear loss slopes can cancel even when the log slopes inferred from the solver runs differ.
                if not np.any(delta) and (application != "exp" or not any(
                    c and dim in geometry_error_nm for c, dim in zip(coeffs, dims)
                )):
                    continue
                # The quality-factor solver consumes changes in log coupling after all tables have contributed.
                if application == "kappa2":
                    # Accumulate the coupling change in the sign convention of the extraction.
                    dln_kappa2[target][world_selection] += sign * delta
                    # Coupling contributions have no separate editable input to change here.
                    continue
                # A change in line-minus-resonance offset implies an opposite change in cold resonance wavelength.
                if out in ("lambda_res_nm_per_nm", "resonance_offset_nm_per_nm"):
                    dlambda_res_nm[world_selection] -= sign * delta    # offset = line - resonance
                # A geometric sensitivity can perturb an independent input only. The relation solver supplies dependent outputs.
                if target not in leaf_arrays:
                    raise RealizeError(f"{jacobian_path}.of.{out}: target {target} is not a given input of this config "
                                       f"(it is free or absent); the geometry cannot move it")
                # A die-wide nominal value needs independent writable ring entries before applying local errors.
                if leaf_arrays[target].shape[1] != N:
                    leaf_arrays[target] = np.broadcast_to(leaf_arrays[target], (B, N)).copy()
                # An additive sensitivity is expressed directly in the units of the physical input.
                if application == "offset":
                    # Add the signed optical change to the worlds sharing this table.
                    leaf_arrays[target][world_selection] += sign * delta
                # A log slope gives the logarithm of the multiplicative change in positive loss.
                elif application == "lnscale":
                    # Exponentiating the log change gives the factor applied to the original loss.
                    leaf_arrays[target][world_selection] *= np.exp(sign * delta)
                else:                                 # 'exp' - the secant as a log-derivative (positive values)
                    # For an ordinary loss derivative, infer the log slope from the actual positive solver evaluations when possible.
                    log_derivatives = _helper_log_loss_sensitivities(jac, out, coeffs, jac["d"],
                        leaf_arrays[target][world_selection])
                    log_change = np.zeros((len(world_indices), N))
                    # Accumulate the changes in logarithmic loss for all perturbed dimensions.
                    for k, dim in enumerate(dims):
                        # Only dimensions drawn for this device contribute to the positive-loss adjustment.
                        if dim in geometry_error_nm:
                            # Multiplying inverse-nanometre log slope by dimensional error gives a dimensionless log change.
                            log_change += log_derivatives[k] * np.broadcast_to(geometry_error_nm[dim], (B,
                                N))[world_selection]
                    # A multiplicative update preserves the sign of the positive nominal loss.
                    leaf_arrays[target][world_selection] *= np.exp(sign * log_change)
    coupling_changes = {}
    # Both through and drop coupling are referenced to the shifted cold resonance.
    for t, disp in _KAPPA2_DISPERSION.items():
        # anchors hold at each device's cold resonance, after the geometry shift dlambda_res_nm.
        # coupler dispersion also changes K^2 at that shifted resonance.
        # phase.py evaluates K^2(lambda_line) = K^2(lambda_res)*exp(D*(lambda_line-lambda_res)).
        # this applies dispersion once at the laser wavelength.
        dispersion_per_nm = np.broadcast_to(np.asarray(leaf_arrays.get(disp, 0.0), float), (B, N))
        coupling_changes[t] = dln_kappa2[t] + dispersion_per_nm * dlambda_res_nm
    diag["geometry_dlambda_res_nm"] = dlambda_res_nm.copy()
    return coupling_changes
