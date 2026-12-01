# Set the coherent coupling between the two traveling waves of each resonance order.
from __future__ import annotations

import math

import numpy as np

from mrm.core import rng
from mrm.params.config import Config
from mrm.params.realization.properties import _packing_readonly_array
from mrm.params.realization.world_draws import _helper_world_normals


# return complex backscatter coefficients shaped `(B, N, orders)`.
# sample independent real and imaginary normals for each device and order.
# normalize so `E[abs(beta)**2] = (splitting/2)**2` and set `rb = 2*pi*beta/FSR`.
# with variation off, beta is real and equals half the splitting.
# an unspecified splitting gives a physically unsplit ring.
# axes - B = number of worlds, N = number of rings.
def _assembly_backscatter_coefficients(
    cfg: Config,  # cfg = device (declared units) - validated device defining the variation or splitting - type Config
    vals: dict[str, np.ndarray],  # vals = values (SI units) - solved frequencies, each with shape (B, N) or broadcast to it - type dict[str, np.ndarray]
    seeds: np.ndarray,  # seeds = seeds (1) - manufacturing seed for each device, shape equal to world count - type np.ndarray
    variation_mode: str,  # variation_mode = mode (1) - sample for device variation or off for the nominal real coupling - type str scalar
    B: int,  # B = worlds (1) - number of simulated devices - type int scalar
    N: int,  # N = rings (1) - number of resonators per device - type int scalar
) -> (
    np.ndarray  # return = coupling (1) - immutable complex amplitude per trip, shape (B, N, orders) where orders counts neighboring longitudinal resonances - type np.ndarray
):
    n_orders = int(cfg.helper_device_value("ring.optics.backscatter_orders"))
    out = np.zeros((B, N, n_orders), dtype=np.complex128)
    # Without a splitting amplitude the counter-propagating ring modes are uncoupled.
    if "ring.optics.backscatter_splitting_ghz" not in vals:
        return _packing_readonly_array(out)
    # The complex coupling magnitude in cycles per second is half the separation between the two resonances.
    half_splitting_hz = np.broadcast_to(np.asarray(vals["ring.optics.backscatter_splitting_ghz"], float), (B, N)) / 2.0
    fsr = np.broadcast_to(np.asarray(vals["derived.optics.fsr_hz"], float), (B, N))
    # With fabrication variation off all resonance orders use the same real reference amplitude.
    if variation_mode == "off":
        beta = np.repeat(half_splitting_hz[:, :, None], n_orders, axis=2).astype(np.complex128)
    else:
        # For a manufactured ring each order has its own pair of Gaussian components.
        stream = int(rng.Stream.VARIATION)
        # A distinct draw address represents each combination of ring and resonance order.
        real_normal = _helper_world_normals(seeds, stream, "ring.optics.backscatter", N * n_orders, 0).reshape(B, N, n_orders)
        # A separate slot makes the imaginary component independent of the real component.
        imag_normal = _helper_world_normals(seeds, stream, "ring.optics.backscatter", N * n_orders, 1).reshape(B, N, n_orders)
        # Dividing the two-component complex draw by the square root of two gives it unit mean-square magnitude.
        beta = half_splitting_hz[:, :, None] * (real_normal + 1j * imag_normal) / math.sqrt(2.0)
    # Multiply cycles per second by two pi and divide by round trips per second to get the per-trip coupling.
    out[...] = 2.0 * math.pi * beta / fsr[:, :, None]
    return _packing_readonly_array(out)
