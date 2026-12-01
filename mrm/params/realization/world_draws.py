# Draw reproducible device variation and shared uncertainty from the experiment's world seeds.
from __future__ import annotations

import zlib
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy.special import ndtri

from mrm.core import rng
from mrm.params.configuration.records import Config, UncertaintyEntry
from mrm.params.realization.properties import RealizeError


# Assign a stable counter to a named physical input so adding another draw preserves existing inputs.
def _helper_draw_counter(
    name: str,  # name = key (1) - full field name in the uncertainty or variation stream - type str scalar
) -> int:  # return = counter (1) - nonnegative identifier passed in the random generator's tick field - type int scalar
    # CRC32 depends only on the UTF-8 bytes. Clearing its sign bit fits the historical counter layout.
    return zlib.crc32(name.encode("utf-8")) & 0x7FFFFFFF


# Draw one independent uniform probability for every world and element of a named input.
# axes - B = number of worlds, E = number of elements drawn per world.
def _helper_world_uniforms(
    seeds: NDArray[np.int64],  # seeds = seeds (1) - seed assigned to each world - type int64 ndarray, shape (B,)
    stream: int,  # stream = source (1) - separate generator stream for uncertainty or variation - type int scalar
    name: str,  # name = key (1) - physical input whose draws should be repeatable - type str scalar
    k: int,  # k = E (elements) - number of random elements for each device - type int scalar
    slot: int = 0,  # slot = component (1) - separate draw within one input and element - type int scalar
) -> NDArray[np.float64]:  # return = probabilities (1) - uniform ranks between zero and one - type float64 ndarray, shape (B, E)
    out = np.empty((seeds.shape[0], k), dtype=np.float64)
    # Each address combines the world seed, physical-input counter, element index, stream and component.
    rng.assembly_uniform_draws(out, seeds, np.int64(stream), np.int64(_helper_draw_counter(name)), np.int64(slot))
    return out


# Turn independently addressed uniform probabilities into standard-normal fabrication errors.
# axes - B = number of worlds, E = number of elements drawn per world.
def _helper_world_normals(
    seeds: NDArray[np.int64],  # seeds = seeds (1) - seed assigned to each device - type int64 ndarray, shape (B,)
    stream: int,  # stream = source (1) - generator stream for the physical source of randomness - type int scalar
    name: str,  # name = key (1) - name distinguishing this input from other random inputs - type str scalar
    k: int,  # k = E (elements) - number of draws per world - type int scalar
    slot: int = 0,  # slot = component (1) - independent component within an input - type int scalar
) -> NDArray[np.float64]:  # return = deviations (1) - draws in standard deviations about zero - type float64 ndarray, shape (B, E)
    # The inverse normal CDF gives the Gaussian deviation having each uniform's probability rank.
    return ndtri(_helper_world_uniforms(seeds, stream, name, k, slot))


# Resolve a base seed or verify that an explicit list identifies every world exactly once by position.
# axes - B = number of worlds.
def _assembly_seed_vector(
    seeds: Any,  # seeds = request (1) - base integer or explicit per-world seeds, with None selecting zero - type Any
    batch: int,  # batch = B (worlds) - number of simulated devices in this batch - type int scalar
) -> NDArray[np.int64]:  # return = seeds (1) - seed for each world in input order - type int64 ndarray, shape (B,)
    # An omitted seed starts a repeatable sequence at zero.
    if seeds is None:
        seeds = 0
    # A scalar base reproduces world b independently as base + b.
    if isinstance(seeds, (int, np.integer)) and not isinstance(seeds, (bool, np.bool_)):
        return rng.assembly_world_seeds(int(seeds), batch)
    values = np.asarray(seeds).reshape(-1)
    # Explicit seeds belong to world positions and must cover this batch.
    if values.size != batch:
        raise RealizeError(f"seeds: expected {batch} per-element seeds, got {values.size}")
    # Fractional, Boolean and out-of-range seeds would change identity if cast to signed 64-bit integers.
    if values.dtype.kind not in "iu" or np.any(values < 0) or np.any(values > np.iinfo(np.int64).max):
        raise RealizeError("seeds must be >= 0 and fit in a signed 64-bit integer")
    return values.astype(np.int64, copy=False)


# Resolve the two seed vectors so device fabrication and shared parameter uncertainty can vary independently.
def _assembly_device_seeds(
    seeds: Any,  # seeds = request (1) - base, per-world sequence or mapping of two seed streams - type Any
    batch: int,  # batch = worlds (worlds) - number of devices requested - type int scalar
    cfg: Config,  # cfg = device (mixed units) - preset providing default seeds for each named stream - type Config
) -> dict[str, NDArray[np.int64]]:  # return = streams (1) - device and uncertainty seed vectors, length batch each - type dict
    # A mapping can vary fabrication while repeating the same shared uncertainty choices, or vice versa.
    if isinstance(seeds, dict):
        device = seeds.get("device", cfg.helper_device_value("experiment.seeds.device", 0))
        uncertainty = seeds.get("uncertainty", cfg.helper_device_value("experiment.seeds.uncertainty", device))
        # Each stream keeps its own base or explicit per-world identities.
        return {"device": _assembly_seed_vector(device, batch), "uncertainty": _assembly_seed_vector(uncertainty, batch)}
    values = _assembly_seed_vector(seeds, batch)
    # Separate arrays can be passed independently even when the two streams use the same numerical seeds.
    return {"device": values, "uncertainty": values.copy()}


# Give each world a writable copy of a physical property on the device axis declared by the schema.
# axes - B = number of worlds, E = one die, all rings or all laser lines according to level.
def _helper_broadcast_device_input(
    value: Any,  # value = base (field units) - scalar or per-element values in the preset - type Any
    level: str,  # level = axis (1) - die, ring or line as specified by the schema - type str scalar
    B: int,  # B = worlds (worlds) - number of devices - type int scalar
    N: int,  # N = rings (rings) - number of rings per device - type int scalar
    L: int,  # L = lines (lines) - number of laser lines per device - type int scalar
    path: str,  # path = key (1) - device field to identify in a shape error - type str scalar
) -> NDArray[np.float64]:  # return = inputs (field units) - separately writable device values - type float64 ndarray, shape (B, E)
    values = np.asarray(value, dtype=np.float64)
    # A die-wide value has one physical location, regardless of the number of rings or lines.
    if level == "die":
        # A per-element list is ambiguous for a property declared once per die.
        if values.ndim != 0:
            raise RealizeError(f"{path}: a die-level leaf must be a scalar")
        # Keep the element axis, even for a single die-wide value.
        return np.full((B, 1), float(values))
    # The schema selects which collection of physical elements receives the property.
    count = N if level == "ring" else L
    # A scalar applies equally to every ring or every line before fabrication errors are drawn.
    if values.ndim == 0:
        return np.full((B, count), float(values))
    # An explicit value for each physical element must cover exactly the declared axis.
    if values.shape != (count,):
        raise RealizeError(f"{path}: expected {count} values for a {level}-level leaf, got shape {values.shape}")
    # Each world starts with the same row and can subsequently receive independent changes.
    return np.tile(values[None, :], (B, 1))


# Get the probability ranks used to draw one shared parameter in each world.
# axes - B = number of worlds.
def _helper_uncertainty_uniforms(
    name: str,  # name = key (1) - named entry in the device uncertainty section - type str scalar
    mode: str,  # mode = design (1) - Latin hypercube or independently sampled worlds - type str scalar
    seeds: NDArray[np.int64],  # seeds = seeds (1) - uncertainty seed per world - type int64 ndarray, shape (B,)
    columns: dict,  # columns = design (1) - one stratified probability column per Latin-hypercube entry - type dict
) -> NDArray[np.float64]:  # return = ranks (1) - probabilities supplied to the field's distribution - type float64 ndarray, shape (B,)
    # Latin hypercube ranks were stratified jointly over the whole requested design.
    if mode == "lhs":
        return columns[name]
    # An independent world uses one addressed draw, shared by all its rings for this uncertainty.
    return _helper_world_uniforms(seeds, int(rng.Stream.UNCERTAINTY), "uncertainty." + name, 1)[:, 0]


# Find the numeric value of a nominal draw before applying it to a physical parameter.
def _helper_nominal_draw(
    entry: UncertaintyEntry,  # entry = law (field units) - numeric uncertainty declaration from the device - type UncertaintyEntry
    mode: str,  # mode = operation (1) - replace, scale or shift the target - type str scalar
) -> float | None:  # return = nominal (field units or 1) - specified draw, neutral modifier or None to keep the base - type float or None
    nominal = entry.fields.get("nominal")
    # An explicit nominal value overrides the neutral value for the operation.
    if isinstance(nominal, (int, float)):
        return float(nominal)
    # An untargeted entry has no base value to scale or shift.
    if entry.fields.get("target") is None:
        return None
    # Multiplying by one or adding zero leaves the base intact. An absolute draw can keep it directly.
    return {"scale": 1.0, "offset": 0.0}.get(mode)
