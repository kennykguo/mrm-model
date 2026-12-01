"""Relate optical attenuation to intrinsic Q and the fraction of loss that heats a ring."""
from __future__ import annotations

import numpy as np

from mrm.params.configuration.definitions import helper_evidence_rank
from mrm.params.device_relations.quantities import (
    LOSS_COMPONENTS, P_A_FCA, P_A_OTH, P_A_RAD, P_A_SCA, P_ETA, P_NG, P_QI,
    _EXACT_RTOL, _LAMBDA_RES_COLD, _TEX_ETA, _TEX_QI, _TWO_PI,
    OverdeterminedError, RelationContext, UnderdeterminedError, validation_relative_difference,
)


# Keep the four independent measurements with the strongest sources for this ring.
def solver_independent_loss_inputs(
    coefficients: np.ndarray,  # coefficients = constraints (1) - one row per observation and one column per attenuation component, shape (observations, 4) - type np.ndarray
    right_side: np.ndarray,  # right_side = targets (1/m) - measured attenuation or zero for a heat-share equation, shape (observations,) - type np.ndarray
    priority: list[int],  # priority = order (1) - observation indices sorted from strongest to weakest evidence - type list[int]
) -> tuple[
    np.ndarray,  # return[0] = losses (1/m) - four attenuation coefficients in budget order, shape (4,) - type np.ndarray
    tuple[int, ...],  # return[1] = sources (1) - indices of the independent observations retained to determine the losses - type tuple[int, ...]
]:
    kept = []
    # Each independent equation fixes one of four losses. A dependent row can only check the same measurement.
    for index in priority:
        # Try the next strongest observation alongside the measurements already retained.
        proposed = kept + [index]
        # Keep the row only when it constrains a previously unresolved combination of losses.
        if np.linalg.matrix_rank(coefficients[proposed]) == len(proposed):
            kept.append(index)
            # Four independent observations determine the four component attenuations.
            if len(kept) == len(LOSS_COMPONENTS):
                # Additional observations can now be predicted from the solution.
                break
    # The four measured components supply an identity matrix, so four independent rows always exist.
    return (
        np.linalg.solve(coefficients[kept], right_side[kept]),
        tuple(kept),
    )


# Reconcile a redundant linewidth or absorption measurement while preserving stronger component measurements.
def solver_redundant_loss_inputs(
    ctx: RelationContext,  # ctx = device (mixed SI units) - known measurements, solved values and their provenance for the current devices - type RelationContext
    extras: tuple[str, ...],  # extras = measurements (1) - supplied intrinsic quality factor or heat fraction alongside the four components - type tuple[str, ...]
    largest_error: float,  # largest_error = residual (1) - maximum discrepancy between the original budget and its additional measurements - type float scalar
) -> (
    set[str]  # return = replaced (1) - paths reconciled to the stronger attenuation measurements - type set[str]
):
    tolerance = ctx.tolerance.get("R4_loss_budget")
    # With no stated measurement tolerance the inputs must already satisfy the equations to roundoff.
    if tolerance is None:
        # Roundoff alone can separate two algebraically equivalent readings.
        if largest_error <= _EXACT_RTOL:
            # The measurements already agree closely enough to retain their original values.
            return set()
        # Larger discrepancies need a stated tolerance before any supplied value can be replaced.
        raise OverdeterminedError(f"R4_loss_budget: every member is given and the relative residual is {largest_error:.3g}")
    # A numerical failure or an excessive initial disagreement cannot justify reconciling these observations.
    if not np.isfinite(largest_error) or largest_error > tolerance:
        # Report the measured disagreement and the device author's permitted bound.
        raise OverdeterminedError(f"R4_loss_budget: relative residual {largest_error:.3g} exceeds tolerance_rel {tolerance:g}")
    # Give the four component measurements and each additional aggregate a stable row number.
    paths = LOSS_COMPONENTS + extras
    # Ties retain the measured component budget, the same order used when no redundant Q or heat share is given.
    ranks = [helper_evidence_rank(ctx.prov.get(path, "assumed")) for path in paths]
    priority = sorted(range(len(paths)), key=ranks.__getitem__)
    # When all component measurements outrank the aggregates their direct sum and ratio determine the answer.
    if set(priority[:4]) == set(range(4)):
        # Only the additional aggregate records need refreshing in this case.
        ctx.notes["R4_loss_budget"] = "the four component measurements determine " + ", ".join(extras)
        # Both derived aggregate values can now be obtained directly from the four retained components.
        return set(extras)
    # At each ring the Q observation fixes total loss. The heat-share observation fixes the ratio of absorbing to total loss.
    samples = np.broadcast_arrays(*(ctx.vals[key] for key in paths), ctx.vals[P_NG], ctx.vals[_LAMBDA_RES_COLD])
    shape = samples[0].shape
    values = np.stack(samples[:len(paths)], axis=-1, dtype=float)
    ratio = _TWO_PI * samples[-2] / samples[-1]
    result = values.copy()
    selected = {}
    # A heat fraction of zero or one can make a different component redundant, so rank the equations per ring.
    for ring in np.ndindex(shape):
        matrix = np.eye(len(paths), 4)
        rhs = values[ring].copy()
        # An additional Q observation fixes total attenuation and a heat fraction fixes its division.
        for row, key in enumerate(extras, start=4):
            # A line-width measurement gives the total loss per unit length.
            if key == P_QI:
                matrix[row] = 1.0
                # Dividing 2*pi*n_g/lambda by intrinsic Q converts linewidth to inverse metres.
                rhs[row] = ratio[ring] / values[ring][row]
            else:
                # A heat fraction eta imposes absorbed attenuation minus eta times total attenuation equal to zero.
                matrix[row] = np.array([1.0, 1.0, 0.0, 0.0]) - values[ring][row]
                rhs[row] = 0.0
        loss, kept = solver_independent_loss_inputs(matrix, rhs, priority)
        # Roundoff in a linear solve can turn an exactly zero physical component into a few negative ulps.
        floor = 64 * np.finfo(float).eps * np.max(np.abs(loss))
        # A negative component larger than floating-point noise is incompatible with a passive device.
        if np.any(loss < -floor):
            # Identify the affected device and ring instead of fitting a negative loss.
            raise OverdeterminedError(f"R4_loss_budget: the strongest measurements require negative attenuation at {ring}")
        # Clamp only the small roundoff residuals permitted by the preceding bound.
        loss = np.maximum(loss, 0.0)
        total = float(np.sum(loss))
        # Zero total loss would make both the inferred linewidth and the heating fraction undefined.
        if total <= 0:
            # This model requires a finite intrinsic quality factor for every simulated ring.
            raise OverdeterminedError(f"R4_loss_budget: the constraints require zero total attenuation at {ring}")
        # Preserve every retained input bit-for-bit. Only unconstrained rows receive a recomputed value.
        predicted = [*loss, *(ratio[ring] / total if key == P_QI else (loss[0] + loss[1]) / total for key in extras)]
        # Write back measurements only where an independent stronger observation determines a different value.
        for index, path in enumerate(paths):
            # Selected observations retain their original values and evidence.
            if index not in kept:
                result[ring][index] = predicted[index]
                selected.setdefault(path, {}).setdefault(kept, []).append(ring)
    # Record the retained sources and any different choices needed at individual world/ring locations.
    for path, patterns in selected.items():
        kept_indices = sorted({i for pattern in patterns for i in pattern})
        inputs = tuple(paths[i] for i in kept_indices)
        # Converting between Q and attenuation also uses the actual group index and cold resonance wavelength.
        if P_QI in inputs or path == P_QI:
            inputs += (P_NG, _LAMBDA_RES_COLD)
        detail = "four strongest independent measurements"
        # When rings use different independent equations, a global list would obscure how this value was selected.
        if len(patterns) > 1 or sum(map(len, patterns.values())) < values[..., 0].size:
            # List each distinct set of sources and the positions where it determines the budget.
            detail += ": " + "; ".join(f"{[paths[j] for j in kept]} at {rings}" for kept, rings in patterns.items())
        # The saved equation identifies both how the component was recomputed and which measurements fixed it.
        ctx.packing_derived_value(path, result[..., paths.index(path)], "R4_loss_budget", inputs,
            "solve the four loss components using total loss = 2 pi n_g/(lambda Q_i) and absorbing loss = heat fraction * total",
            detail, tex=_TEX_QI + r",\quad " + _TEX_ETA, eq="5.24, 3.46")
    # A reader can look up each corrected path in the parameter explanation.
    ctx.notes["R4_loss_budget"] = "recomputed " + ", ".join(selected)
    return set(selected)


# Derive the optical linewidth and the heat actually deposited in the ring from four loss measurements.
def solver_optical_loss_budget(
    ctx: RelationContext,  # ctx = device (mixed SI units) - known measurements, solved values and their provenance for the current devices - type RelationContext
) -> (
    None  # return = None - store the measured loss split and the intrinsic linewidth and heating fraction it implies - type None
):
    known = [ctx.helper_has_value(path) for path in LOSS_COMPONENTS]
    # Without component measurements the Q solve and the given heat fraction determine both loss paths.
    if not any(known):
        return
    # A partial budget leaves unspecified power unassigned between heat, scattering and radiation.
    if not all(known):
        missing = [path for path, given in zip(LOSS_COMPONENTS, known) if not given]
        # List all missing components so the measurement can be completed.
        raise UnderdeterminedError(f"R4_loss_budget: give all four loss-budget components or none (missing {missing})")
    name = "R4_loss_budget"
    vals = ctx.vals
    # Total intrinsic attenuation is the sum of both absorption mechanisms, scattering and radiation.
    total = sum(vals[path] for path in LOSS_COMPONENTS)
    # All contributions to passive attenuation must be finite and nonnegative with some total loss.
    if not np.all(np.isfinite(total) & (total > 0)) or any(np.any(vals[path] < 0) for path in LOSS_COMPONENTS):
        # An invalid total would yield an infinite Q or a physically impossible loss partition.
        raise ValueError(f"{name}: loss components must be nonnegative and total intrinsic loss must be > 0 and finite")
    # Convert the sum to intrinsic Q and divide absorption by total to predict the heat fraction.
    predicted = {P_QI: _TWO_PI * vals[P_NG] / (vals[_LAMBDA_RES_COLD] * total),
                 P_ETA: (vals[P_A_FCA] + vals[P_A_OTH]) / total}
    extras = tuple(key for key in predicted if ctx.helper_has_value(key))
    recomputed = set()
    # Independently supplied aggregate measurements are additional constraints on the four components.
    if extras:
        error = max(validation_relative_difference(vals[key], predicted[key]) for key in extras)
        recomputed = solver_redundant_loss_inputs(ctx, extras, error)
    # A strong aggregate measurement can have corrected an individual component, so use the final budget for the plant.
    heating = vals[P_A_FCA] + vals[P_A_OTH]
    escaping = vals[P_A_SCA] + vals[P_A_RAD]
    total = sum(vals[path] for path in LOSS_COMPONENTS)
    # Derive intrinsic Q when absent or when all four component measurements have stronger evidence.
    if P_QI not in extras or (P_QI in recomputed and P_QI not in ctx.derivations):
        # Divide 2*pi*n_g by wavelength times the reconciled loss to obtain intrinsic Q.
        ctx.packing_derived_value(P_QI, _TWO_PI * vals[P_NG] / (vals[_LAMBDA_RES_COLD] * total), name,
            LOSS_COMPONENTS + (P_NG, _LAMBDA_RES_COLD), "Q_i = 2 pi n_g/(lambda_res times total loss)",
            tex=_TEX_QI, eq="5.24, 3.46")
    # A measured heat fraction is retained unless the stronger sources imply a replacement.
    if P_ETA not in extras or (P_ETA in recomputed and P_ETA not in ctx.derivations):
        # Only absorption deposits the ring heat represented by the heat-fraction parameter.
        ctx.packing_derived_value(P_ETA, heating / total, name, LOSS_COMPONENTS,
            "heat fraction = absorbed loss / total intrinsic loss", tex=_TEX_ETA)
    ctx.packing_derived_value("derived.optics.alpha_heat_per_m", heating, name, (P_A_FCA, P_A_OTH),
        "alpha_fca + alpha_other_abs", tex=r"\alpha_{\mathrm{heat}} = \alpha_{\mathrm{FCA}} + \alpha_{\mathrm{other}}")
    # Scattered and radiated light leave the optical mode without depositing heat in this model.
    ctx.packing_derived_value("derived.optics.alpha_nonheat_per_m", escaping, name, (P_A_SCA, P_A_RAD),
        "alpha_scatter + alpha_rad", tex=r"\alpha_{\mathrm{nonheat}} = \alpha_{\mathrm{scat}} + \alpha_{\mathrm{rad}}")


# Compare the solved loss budget with both total linewidth and the absorbing share.
def validation_loss_budget(
    v: dict,  # v = values (mixed SI units) - supplied and derived arrays keyed by their physical parameter paths - type dict
) -> (
    float  # return = closure (1) - largest discrepancy in measured total loss or absorbing share, zero when the component budget is absent - type float scalar
):
    # Without a component budget this relation supplies no independent measurement.
    if not any(key in v for key in LOSS_COMPONENTS):
        # The separate heat-fraction test covers a device described only by aggregate intrinsic loss.
        return 0.0
    # Sum the saved component coefficients before reconstructing linewidth and absorption fraction.
    total = sum(v[path] for path in LOSS_COMPONENTS)
    return max(validation_relative_difference(v[P_QI], _TWO_PI * v[P_NG] / (v[_LAMBDA_RES_COLD] * total)),
               validation_relative_difference(v[P_ETA], (v[P_A_FCA] + v[P_A_OTH]) / total))
