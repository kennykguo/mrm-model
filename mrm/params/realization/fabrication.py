# Draw the manufacturing spread of a device property and correlate local errors by ring position.
from __future__ import annotations

import math

import numpy as np
from scipy.special import ndtr, ndtri
from scipy.stats import truncnorm

from mrm.core import rng
from mrm.params import schema
from mrm.params.config import Config
from mrm.params.realization.properties import LayoutParams, RealizeError
from mrm.params.realization.world_draws import _helper_world_uniforms


# return a factor that turns independent ring draws into correlated draws.
# use `correlation = exp(-distance / correlation_length)` with both distances in um.
# add small diagonal jitter for the factorization.
# return None when no correlation length is set.
# apply the factor with `z @ chol.T`.
def _assembly_ring_correlation_factor(
    layout: LayoutParams,  # layout = layout (m) - positions and center distances of the rings on one die - type LayoutParams
    corr_um: float | None,  # corr_um = length (um) - separation where the correlation of local errors decays to one over e - type float | None
    uniform_marginals: bool = False,  # uniform_marginals = distribution (1) - use Gaussian ranks to obtain uniforms with the requested Pearson correlation - type bool scalar
) -> (
    np.ndarray | None  # return = factor (1) - lower triangle mapping independent local errors to correlated ring errors, shape equal to the ring-distance matrix, or None - type np.ndarray | None
):
    # Without a decay length, the existing local draws remain independent.
    if not corr_um:
        return None
    # Ring separations and the correlation length must use the same length unit.
    distances_um = layout.ring_distance_m * 1e6
    # Exponential covariance is one on the diagonal and falls by a factor of e over one correlation length.
    correlation = np.exp(-distances_um / float(corr_um))
    # Uniform ranks of Gaussian pairs have Pearson correlation six over pi times arcsine of half the Gaussian correlation.
    if uniform_marginals:
        # Invert that relation so the requested distance law holds for the uniform errors themselves.
        correlation = 2.0 * np.sin((math.pi / 6.0) * correlation)
    # A tiny diagonal term keeps the Cholesky factor defined even for coincident positions.
    try:
        return np.linalg.cholesky(correlation + 1e-12 * np.eye(correlation.shape[0]))
    except np.linalg.LinAlgError as exc:
        # Sampling requires a positive semidefinite joint correlation matrix for this ring geometry.
        raise RealizeError("the specified correlation cannot be realized for this ring layout and distribution") from exc


# apply path-specific device variation to config-unit arrays in place.
# draw a shared die component and a ring or line component from separate slots.
# offset adds the draw.
# scale multiplies by an exponential.
# `rel_sigma` uses a relative local spread.
# ring draws can be correlated by layout distance.
# when truncation is enabled, a supported single normal offset component uses exact inverse-CDF truncation.
# other cases clip to the leaf range and record the clipped fraction in diagnostics.
def _assembly_leaf_variation(
    cfg: Config,  # cfg = device (declared units) - validated device defining the variation or splitting - type Config
    leaf_arrays: dict[str, np.ndarray],  # leaf_arrays = fields (declared units) - writable inputs in preset units, each with shape (worlds, elements) where worlds counts devices and elements counts rings, lines or one die - type dict[str, np.ndarray]
    seeds: np.ndarray,  # seeds = seeds (1) - manufacturing seed for each device, shape equal to world count - type np.ndarray
    layout: LayoutParams,  # layout = layout (m) - positions and center distances of the rings on one die - type LayoutParams
    B: int,  # B = worlds (1) - number of simulated devices - type int scalar
    N: int,  # N = rings (1) - number of resonators per device - type int scalar
    L: int,  # L = lines (1) - number of laser wavelengths on the input bus - type int scalar
    diag: dict,  # diag = record (1) - destination for the fraction of values clipped for each preset field - type dict
) -> (
    None  # return = None - replace the independent physical inputs with their manufactured values in place - type None
):
    # Each configured property has separate streams for its die and local fabrication errors.
    for path in sorted(cfg.variation):
        entry = cfg.variation[path].fields
        key = schema.SCHEMA[path]
        level = entry.get("level", key.level)
        dist = entry.get("dist", "normal")
        # Offsets have the input unit. Lognormal or explicitly fractional spreads multiply the preset value.
        mode = entry.get("mode", "scale" if (dist == "lognormal" or "rel_sigma" in entry) else "offset")
        name = f"variation.{path}"
        base = leaf_arrays[path]
        # A ring spread needs an entry for each ring even when the preset supplies one common value.
        if level == "ring" and base.shape[1] != N:
            base = np.broadcast_to(base, (B, N)).copy()
        # A laser-line spread similarly needs an entry for each wavelength.
        if level == "line" and base.shape[1] != L:
            base = np.broadcast_to(base, (B, L)).copy()
        k = {"die": 1, "ring": N, "line": L}[level]
        sigma_die = float(entry.get("die_sigma", 0.0))
        sigma_element = float(entry.get("ring_sigma", entry.get("line_sigma", 0.0)))
        rel_sigma = float(entry.get("rel_sigma", 0.0))
        stream = int(rng.Stream.VARIATION)
        # The preset range limits fabrication draws only when truncation is enabled.
        range_lo, range_hi = (cfg.leaves[path].range or (None, None)) if entry.get("truncate", True) else (None, None)
        # exact truncation is available for one spread component without ring correlation.
        single_component = ((sigma_die == 0.0) + (sigma_element == 0.0 and rel_sigma == 0.0) == 1
                  and not entry.get("corr_length_um"))
        # A centered uniform interval of total width two times the square root of three has unit variance.
        if dist == "uniform":
            # Scale a unit-interval die draw to the requested zero-mean, unit-variance uniform law.
            die_draw = math.sqrt(3.0) * (2.0 * _helper_world_uniforms(seeds, stream, name, 1, 0) - 1.0)
            # Use the independent local stream for the ring or laser-line component.
            element_uniform = _helper_world_uniforms(seeds, stream, name, k, 1)
            # A linear transform gives a centered uniform local error with unit variance.
            element_draw = math.sqrt(3.0) * (2.0 * element_uniform - 1.0)
        else:
            # For a normal law, reserve independent probability ranks for the die and each local element.
            die_uniform = _helper_world_uniforms(seeds, stream, name, 1, 0)
            element_uniform = _helper_world_uniforms(seeds, stream, name, k, 1)
            # An independent additive normal may be sampled directly within its bounds while retaining its probability law.
            if (single_component and mode == "offset" and range_lo is not None and dist == "normal"
                    and (sigma_die == 0.0 or level == "die")):
                # exact truncation of a single normal component to the leaf range (inverse CDF)
                sigma = sigma_element if sigma_element else sigma_die
                # A fixed range represents a deterministic property regardless of the declared spread.
                if range_lo == range_hi:
                    leaf_arrays[path] = np.full_like(base, range_lo)
                    # The deterministic value fully specifies this input.
                    continue
                # Use the same die or local random stream as an unbounded draw of this property.
                u = element_uniform if sigma_element else die_uniform
                # Subtract the nominal value and divide by its standard deviation to express the lower bound in normal units.
                a = (range_lo - base) / sigma
                # Use the same origin and scale for the upper bound.
                b = (range_hi - base) / sigma
                # The truncated-normal quantile gives the bounded offset in standard deviations. Convert it back to input units.
                leaf_arrays[path] = base + sigma * truncnorm.ppf(u, a, b)
                # This input already obeys both its range and the requested conditional law.
                continue
            die_draw, element_draw = ndtri(die_uniform), ndtri(element_uniform)
        # Spatial correlation applies to local errors at the physical ring positions.
        if level == "ring":
            chol = _assembly_ring_correlation_factor(layout, entry.get("corr_length_um"), uniform_marginals=dist == "uniform")
            # Without a specified length, each ring keeps its original independent draw.
            if chol is not None:
                # Each row holds one world, so the lower correlation factor multiplies on the right after transposition.
                if dist == "uniform":
                    # Correlate Gaussian quantiles, then use their ranks to recover uniform marginals with bounded support.
                    rank = ndtr(ndtri(element_uniform) @ chol.T)
                    # Scale each probability rank into the uniform interval with zero mean and unit variance.
                    element_draw = math.sqrt(3.0) * (2.0 * rank - 1.0)
                else:
                    # A linear combination of normal variables remains normal with the prescribed covariance.
                    element_draw = element_draw @ chol.T
        # A relative local tolerance scales the nominal value by one plus a fractional deviation.
        if rel_sigma:
            # The die-level log-scale term multiplies the local fractional response of every ring or line on the die.
            new = base * (1.0 + rel_sigma * element_draw) * (np.exp(sigma_die * die_draw) if sigma_die else 1.0)
        else:
            # Independent die and element deviations add in the units chosen for this variation mode.
            delta = sigma_die * die_draw + sigma_element * element_draw
            # An offset shifts the original input in its declared units.
            if mode == "offset":
                # The manufactured value is the nominal input plus the total signed offset.
                new = base + delta
            else:
                # For a logarithmic spread, exponentiating the total deviation gives a positive scale factor.
                new = base * np.exp(delta)
        # Compound draws use the physical bounds by clipping after the full device variation has been applied.
        if range_lo is not None:
            clipped = np.clip(new, range_lo, range_hi)
            clipped_count = int(np.count_nonzero(clipped != new))
            # Store a clipping diagnostic only for properties whose probability distribution was changed by the bounds.
            if clipped_count:
                # The denominator counts all world and element entries for this property.
                diag["clipped"][path] = clipped_count / new.size
            new = clipped
        leaf_arrays[path] = new
