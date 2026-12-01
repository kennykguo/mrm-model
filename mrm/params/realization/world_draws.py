# Draw independent reproducible device and uncertainty values from the experiment seeds.
from __future__ import annotations

import zlib

import numpy as np
from scipy.special import ndtr, ndtri

from mrm.core import rng
from mrm.params.config import Config
from mrm.params.realization.properties import (
    RealizeError,
)


# stable 31-bit id of an entry name (the 'tick' word of the Philox counter).
def _entry_id(name: str) -> int:
    return zlib.crc32(name.encode("utf-8")) & 0x7FFFFFFF


# return `(B, k)` uniform draws keyed independently of call order.
# the seed and stream form the random key.
# the counter uses a stable entry-name ID, the index along the drawn axis, and `slot` for separate draw components.
def _uniform(seeds: np.ndarray, stream: int, name: str, k: int, slot: int = 0) -> np.ndarray:
    out = np.empty((seeds.shape[0], k), dtype=np.float64)
    rng.assembly_uniform_draws(out, seeds.astype(np.int64), np.int64(stream), np.int64(_entry_id(name)), np.int64(slot))
    return out


# return `(B, k)` standard normal draws using the inverse normal CDF.
def _normal(seeds: np.ndarray, stream: int, name: str, k: int, slot: int = 0) -> np.ndarray:
    return ndtri(_uniform(seeds, stream, name, k, slot))


# return separate device and uncertainty seed arrays, each shaped `(B,)`.
# an integer seed s expands to s + b for batch element b.
# explicit seed arrays must have B nonnegative values.
# a mapping can specify the two streams separately.
def _seed_arrays(seeds, batch: int, cfg: "Config") -> dict[str, np.ndarray]:
    def one(s, default):
        if s is None:
            s = default
        if isinstance(s, (int, np.integer)):
            return rng.assembly_world_seeds(int(s), batch)
        seed_array = np.asarray(s, dtype=np.int64).reshape(-1)
        if seed_array.shape[0] != batch:
            raise RealizeError(f"seeds: expected {batch} per-element seeds, got {seed_array.shape[0]}")
        if np.any(seed_array < 0):
            raise RealizeError("seeds must be >= 0")
        return seed_array
    if isinstance(seeds, dict):
        device_seeds = seeds.get("device", cfg.get("experiment.seeds.device", 0))
        uncertainty_seeds = seeds.get("uncertainty", cfg.get("experiment.seeds.uncertainty", device_seeds))
        return {"device": one(device_seeds, 0), "uncertainty": one(uncertainty_seeds, 0)}
    s = one(seeds, 0)
    return {"device": s, "uncertainty": s.copy()}


# expand a config value to its world and device axes as float64.
# a scalar fills the level.
# ring and line inputs may instead supply one value per ring or line.
# die-level inputs must be scalars.
# output shapes are `(B, 1)`, `(B, N)`, and `(B, L)` respectively.
def _broadcast(value, level: str, B: int, N: int, L: int, path: str) -> np.ndarray:
    v = np.asarray(value, dtype=np.float64)
    if level == "die":
        if v.ndim != 0:
            raise RealizeError(f"{path}: a die-level leaf must be a scalar")
        return np.full((B, 1), float(v))
    n = N if level == "ring" else L
    if v.ndim == 0:
        return np.full((B, n), float(v))
    if v.shape != (n,):
        raise RealizeError(f"{path}: expected {n} values for a {level}-level leaf, got shape {v.shape}")
    return np.tile(v[None, :], (B, 1))


# {choice — {path — alternative name | value}} of a hypothesis entry (config's helper, imported lazily).
def _hypothesis_choices(e) -> dict:
    from mrm.params.config import _assembly_hypothesis_choices
    return _assembly_hypothesis_choices(e)


# (B,) uniforms of one uncertainty entry — its Latin-hypercube column, or counter-RNG draws.
def _draw_uniform(e_name: str, mode: str, seeds: np.ndarray, lhs_cols: dict) -> np.ndarray:
    if mode == "lhs":
        return lhs_cols[e_name]
    return _uniform(seeds, int(rng.Stream.UNCERTAINTY), "uncertainty." + e_name, 1)[:, 0]


# transform `(B,)` uniforms into the entry's requested distribution.
# intervals use uniform, log-uniform, or triangular draws.
# distributions use normal or lognormal draws.
# truncate by mapping uniforms into the allowed normal-CDF interval before inversion.
# for lognormal entries, `mean` is the multiplicative center in `mean * exp(sigma*z)`, which is the median.
def _interval_x(e, u: np.ndarray) -> np.ndarray:
    spec = e.fields
    if e.kind == "interval":
        lo, hi = float(spec["low"]), float(spec["high"])
        distribution = spec.get("dist", "uniform")
        if distribution == "uniform":
            return lo + (hi - lo) * u
        if distribution == "loguniform":
            return np.exp(np.log(lo) + (np.log(hi) - np.log(lo)) * u)
        # triangular with the mode at the nominal (or the midpoint)
        peak = float(spec.get("nominal", 0.5 * (lo + hi))) if isinstance(spec.get("nominal"), (int,
            float)) else 0.5 * (lo + hi)
        peak_cdf = (peak - lo) / (hi - lo) if hi > lo else 0.5
        return np.where(u < peak_cdf, lo + np.sqrt(u * (hi - lo) * (peak - lo)),
            hi - np.sqrt((1 - u) * (hi - lo) * (hi - peak)))
    mean, sigma = float(spec["mean"]), float(spec["sigma"])
    lognormal = spec.get("dist", "normal") == "lognormal"
    truncate = spec.get("truncate")
    if truncate:
        # map bounds into normal coordinates before the inverse CDF.
        # for lognormal draws, z = ln(x/mean)/sigma.
        # a nonpositive lower bound gives no lower restriction.
        bounds = np.asarray(truncate, float)
        if lognormal:
            with np.errstate(divide="ignore"):
                normal_bounds = np.log(np.maximum(bounds, 0.0) / mean) / max(sigma, 1e-300)
        else:
            normal_bounds = (bounds - mean) / max(sigma, 1e-300)
        a, b = normal_bounds
        u = ndtr(a) + u * (ndtr(b) - ndtr(a))
    z = ndtri(np.clip(u, 1e-300, 1 - 1e-16))
    if lognormal:
        return mean * np.exp(sigma * z)
    return mean + sigma * z


# return a numeric nominal draw, or the neutral scale or offset.
# without an explicit nominal, use 1 for a targeted scale and 0 for an offset.
# return None for an absolute or untargeted entry so the caller keeps its base value.
def _interval_nominal(e, base_mode: str) -> float | None:
    nominal = e.fields.get("nominal")
    if isinstance(nominal, (int, float)):
        return float(nominal)
    if e.target is None:
        return None
    return {"scale": 1.0, "offset": 0.0}.get(base_mode)
