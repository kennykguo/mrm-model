# Realize static line errors, drift rates and independent seed streams.
from __future__ import annotations

from numpy.typing import ArrayLike
from numpy.typing import DTypeLike
from numpy.typing import NDArray
import math
import numpy as np
from mrm.core import rng
from mrm.plant.light_source.constants import (
    LASER_ACCURACY_DEMONSTRATED_HZ, SECONDS_PER_24H, _TAG_RATE_F, _TAG_RATE_P, _TAG_STATIC,
)
from mrm.plant.light_source.grid import (
    LineTable,
)


# Python API
# copy a scalar or per-world input into a (B,) array.
# axes - B = simulated worlds.
def helper_broadcast_world_values(
    x: ArrayLike,  # x = x (input units) - parameter to broadcast to the requested layout - type array-like, broadcast to (B,)
    B: int,  # B = B (1) - number of simulated devices - type int scalar
    name: str,  # name = name (1) - parameter name for shape diagnostics - type str scalar
    dtype: DTypeLike = np.float64,  # dtype = dtype (1) - requested NumPy storage type - type DTypeLike
) -> (
    np.ndarray  # return = x (input units) - world vector in the requested dtype - type numeric ndarray, shape (B,)
):
    array = np.asarray(x, dtype=dtype).reshape(-1)
    # a scalar parameter is shared across every simulated device.
    if array.size == 1:
        return np.full(B, array[0], dtype=dtype)
    # any nonscalar vector needs exactly one entry per device.
    if array.size != B:
        raise ValueError(f"{name}: shape {np.shape(x)} is not scalar or (B={B},)")
    return array.copy()


# copy and broadcast an input to (B, L).
# a 1-D input with L entries is per line.
# otherwise a valid 1-D input must have B entries and is per world.
# when B == L, pass (B, 1) explicitly for per-world input.
# axes - B = simulated worlds, L = laser lines.
def helper_broadcast_line_values(
    x: ArrayLike,  # x = x (input units) - parameter to broadcast to the requested layout - type array-like, broadcast to (B,L)
    B: int,  # B = B (1) - number of simulated devices - type int scalar
    L: int,  # L = L (1) - number of optical lines - type int scalar
    name: str,  # name = name (1) - parameter name for shape diagnostics - type str scalar
    dtype: DTypeLike = np.float64,  # dtype = dtype (1) - requested NumPy storage type - type DTypeLike
) -> (
    np.ndarray  # return = x (input units) - world-by-line field in the requested dtype - type numeric ndarray, shape (B,L)
):
    array = np.asarray(x, dtype=dtype)
    # interpret a line-length vector along the optical line axis.
    if array.ndim == 1:
        # a world-length vector needs a singleton line axis instead.
        array = array.reshape(1, -1) if array.shape[0] == L else array.reshape(-1, 1)
    # broadcasting creates the full device-by-line layout consumed by the kernel.
    try:
        return np.ascontiguousarray(np.broadcast_to(array, (B, L))).copy()
    except ValueError:
        # identify the offending laser parameter when its axes are incompatible.
        raise ValueError(f"{name}: shape {np.shape(x)} does not broadcast to (B={B}, L={L})") from None


# Counter-RNG keys (B,) uint64 for per-world seeds and a stream number (mrm.core.rng.Stream).
# axes - B = simulated worlds.
def assembly_world_stream_keys(
    seeds: ArrayLike,  # seeds = seed (1) - random seed for each simulated device - type array-like, broadcast to (B,)
    B: int,  # B = B (1) - number of simulated devices - type int scalar
    stream: str | int,  # stream = stream (1) - counter random stream identifier - type str | int
) -> (
    NDArray[np.uint64]  # return = keys (1) - counter random keys for each world - type uint64 ndarray, shape (B,)
):
    seeds = helper_broadcast_world_values(seeds, B, "seeds", np.int64)
    return np.array([rng.helper_world_stream_key(int(s), int(stream)) for s in seeds], dtype=np.uint64)


# return device-seeded uniform draws for every world/line and world/module pair.
# use VARIATION with tag as its tick index.
# module draws occupy indices after the L line draws.
# axes - B = simulated worlds, L = laser lines, R = source lasers.
def helper_device_uniform_draws(
    device_seeds: ArrayLike,  # device_seeds = seed (1) - random seed for each simulated device - type array-like, broadcast to (B,)
    lines: LineTable,  # lines = grid (mixed units) - ordered optical frequencies and source module indices - type LineTable
    tag: int,  # tag = tag (1) - counter that identifies the device parameter being sampled - type int scalar
    slot: int,  # slot = s (1) - random draw slot identifying frequency or power - type int scalar
) -> tuple[
    NDArray[np.float64],  # return[0] = u_L (1) - uniform device draw per optical line - type float64 ndarray, shape (B,L)
    NDArray[np.float64],  # return[1] = u_M (1) - shared uniform draw per laser module - type float64 ndarray, shape (B,R)
]:
    seeds = np.atleast_1d(np.asarray(device_seeds, dtype=np.int64))
    n_worlds, n_lines, n_modules = seeds.size, lines.helper_line_count, lines.helper_source_module_count
    keys = assembly_world_stream_keys(seeds, n_worlds, rng.Stream.VARIATION)
    line_draws = np.array([[rng.helper_uniform_draw(keys[b], l, tag, slot) for l in range(n_lines)] for b in range(n_worlds)])
    # module-level random draws use indices after all line-level draws to keep the streams independent.
    module_draws = np.array([[rng.helper_uniform_draw(keys[b], n_lines + m, tag,
        slot) for m in range(n_modules)] for b in range(n_worlds)])
    return (
        line_draws,
        module_draws,
    )


# static absolute frequency error (B, L), Hz, per device (Stream.VARIATION, device seed).
# e_l = bound [w U_m + (1 - w) U_l] with U uniform in [-1, 1] (dist 'uniform' - |e| <= bound always) or standard
# normals scaled so that the bound is 3 sigma (dist 'normal3sigma') - m = the line's source laser, w = common_weight (0 - independent lines - 1 - one offset per module).
# defaults - +-15 GHz demonstrated (YOLE) - the spec
# corner is LASER_ACCURACY_SPEC_HZ = 20 GHz.
# do not add it on top of a realized laser.line_offset_ghz (realize already puts that leaf's variation in PlantParams.laser.line_freq_hz).
# axes - B = simulated worlds, L = laser lines.
def physics_static_frequency_errors(
    device_seeds: ArrayLike,  # device_seeds = seed (1) - random seed for each simulated device - type array-like, broadcast to (B,)
    lines: LineTable,  # lines = grid (mixed units) - ordered optical frequencies and source module indices - type LineTable
    bound_hz: float = LASER_ACCURACY_DEMONSTRATED_HZ,  # bound_hz = Delta_f_max (Hz) - specified absolute static frequency error scale - type float scalar
    *,
    common_weight: float = 0.0,  # common_weight = rho (1) - share of static error common to lines of one module - type float scalar
    dist: str = "uniform",  # dist = law (1) - uniform or three-sigma Gaussian error model - type str scalar
) -> (
    NDArray[np.float64]  # return = Delta_f (Hz) - realized static carrier frequency error - type float64 ndarray, shape (B,L)
):
    # the shared variance or amplitude fraction must stay between zero and one.
    if not 0.0 <= common_weight <= 1.0:
        raise ValueError("common_weight must be in [0, 1]")
    line_uniforms, module_uniforms = helper_device_uniform_draws(device_seeds, lines, _TAG_STATIC, 0)
    if dist == "uniform":
        # shift unit uniform draws to symmetric deviations around the nominal frequency.
        line_errors, module_errors = 2.0 * line_uniforms - 1.0, 2.0 * module_uniforms - 1.0
        # a convex mixture preserves the stated maximum uniform frequency error.
        return bound_hz * (common_weight * module_errors[:, lines.source_laser] + (1.0 - common_weight) * line_errors)
    # the Gaussian specification interprets the absolute bound as three standard deviations.
    if dist == "normal3sigma":
        from scipy.special import ndtri
        line_errors, module_errors = ndtri(line_uniforms), ndtri(module_uniforms)
        common_variance_fraction = common_weight
        # independent normal components add in variance so their coefficients enter as square roots.
        return bound_hz / 3.0 * (math.sqrt(common_variance_fraction) * module_errors[:,
            lines.source_laser] + math.sqrt(1.0 - common_variance_fraction) * line_errors)
    raise ValueError("dist must be 'uniform' or 'normal3sigma'")


# (linear rate, random-walk coefficient) consistent with a 24 h drift bound (ASSUMED split - module comments).
# bound - Hz (frequency, e.g. 3.5e9 for 0.02 nm at 1310 nm) or a fraction (power, 0.025).
# mode 'linear' - per-line rates uniform in [-bound, +bound]/24 h (device stream - needs device_seeds and lines), no random walk - 'worst_linear' - every line at +bound/24 h - 'random_walk' - no linear part, a random
# walk whose 24 h rms is bound/2 (95 % of lines inside the bound) - 'none' - zeros.
# returns (rate - scalar or (B, L), rw per sqrt(s)).
# axes - B = simulated worlds, L = optical lines.
def physics_drift_coefficients_from_daily_bound(
    bound: float,  # bound = Delta_24h (input units) - specified daily frequency or relative power excursion - type float scalar
    mode: str,  # mode = mode (1) - drift model selector - type str scalar
    *,
    device_seeds: ArrayLike | None = None,  # device_seeds = seed (1) - random seed for each simulated device - type array-like, broadcast to (B,) or None
    lines: LineTable | None = None,  # lines = grid (mixed units) - ordered optical frequencies and source module indices - type LineTable or None
    what: str = "freq",  # what = quantity (1) - frequency or power tag for independent draws - type str scalar
) -> tuple[
    float | np.ndarray,  # return[0] = v (input units/s) - linear drift rate as a scalar or shape (B, L) - type float | np.ndarray
    float,  # return[1] = sigma (input units/sqrt(s)) - random walk amplitude - type float scalar
]:
    # the disabled drift model has neither deterministic nor stochastic growth.
    if mode == "none":
        return (
            0.0,
            0.0,
        )
    # a constant rate reaches the stated bound after one day.
    if mode == "worst_linear":
        # divide the daily excursion by seconds per day for the deterministic slope.
        return (
            bound / SECONDS_PER_24H,
            0.0,
        )
    # random-walk spread grows as the square root of elapsed time.
    if mode == "random_walk":
        # choose the walk amplitude so two standard deviations reach the daily bound.
        return (
            0.0,
            0.5 * bound / math.sqrt(SECONDS_PER_24H),
        )
    # signed linear rates vary across realized devices and lines.
    if mode == "linear":
        # individual line draws need both the device seed and the channel identity.
        if device_seeds is None or lines is None:
            raise ValueError("mode 'linear' draws per-line rates: give device_seeds and lines")
        # separate frequency and power draw keys so their signed drifts are independent.
        ul, _um = helper_device_uniform_draws(device_seeds, lines, _TAG_RATE_F if what == "freq" else _TAG_RATE_P, 0)
        # divide the signed daily excursion by one day to obtain the per-second slope.
        return (
            bound * (2.0 * ul - 1.0) / SECONDS_PER_24H,
            0.0,
        )
    raise ValueError("mode must be one of 'none', 'linear', 'worst_linear', 'random_walk'")
