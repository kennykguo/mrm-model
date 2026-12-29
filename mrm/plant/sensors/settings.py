# Shape per-device sensor settings and convert analog limits into converter settings.
from __future__ import annotations

from numpy.typing import ArrayLike
from numpy.typing import DTypeLike
from numpy.typing import NDArray
import numpy as np
from mrm.core import rng
from mrm.plant.sensors.constants import (
    PAT2_C_INT_F, PAT2_T_INT_S, PAT2_V_REF_V, _SLOT_INL,
)


# Python API
# copy an input into a contiguous (B, N) array.
# a 1-D input with N entries is per ring.
# otherwise a valid 1-D input must have B entries and is per world.
# when B == N, use (B, 1) explicitly for per-world values.
# name identifies shape errors.
# axes - B = simulated worlds, N = rings or lanes.
def packing_ring_parameter_array(
    x: ArrayLike,  # x = x (parameter units) - shared, per-world or per-ring hardware setting - type array-like, broadcast to (B,N)
    B: int,  # B = B (1) - number of independent simulated devices - type int scalar
    N: int,  # N = N (1) - rings per device - type int scalar
    name: str,  # name = name (1) - field name used for diagnostics - type str scalar
    dtype: DTypeLike = np.float64,  # dtype = dtype (1) - requested storage type - type DTypeLike
) -> (
    np.ndarray  # return = x (parameter units) - writable per-ring values in the requested storage type - type numeric ndarray, shape (B,N)
):
    array = np.asarray(x, dtype=dtype)
    # a one-dimensional input supplies per-ring or per-world values.
    if array.ndim == 1:
        # a length equal to the ring count selects the ring axis in an ambiguous square bank.
        array = array.reshape(1, -1) if array.shape[0] == N else array.reshape(-1, 1)
    # reject incompatible parameter layouts before the tick kernel uses them.
    try:
        # make a writable contiguous copy after expanding shared values to the full bank.
        return np.ascontiguousarray(np.broadcast_to(array, (B, N))).copy()
    except ValueError:
        # include both axis sizes so the caller can distinguish per-ring values from per-world values.
        raise ValueError(f"{name}: shape {np.shape(x)} does not broadcast to (B={B}, N={N})") from None


# copy a scalar or per-world input into a (B,) array.
# axes - B = simulated worlds.
def packing_world_parameter_array(
    x: ArrayLike,  # x = x (parameter units) - shared or per-device hardware setting - type array-like, broadcast to (B,)
    B: int,  # B = B (1) - number of independent simulated devices - type int scalar
    name: str,  # name = name (1) - field name used for diagnostics - type str scalar
    dtype: DTypeLike = np.float64,  # dtype = dtype (1) - requested storage type - type DTypeLike
) -> (
    np.ndarray  # return = x (parameter units) - per-world parameter in the requested storage type - type numeric ndarray, shape (B,)
):
    array = np.asarray(x, dtype=dtype).reshape(-1)
    # a singleton parameter supplies one common value to every world.
    if array.size == 1:
        return np.full(B, array[0], dtype=dtype)
    # otherwise every world must have its own explicit parameter.
    if array.size != B:
        raise ValueError(f"{name}: shape {np.shape(x)} is not scalar or (B={B},)")
    return array.copy()


# return one uint64 counter-RNG key per world for a named stream.
# use these keys in Python banks and compiled kernels so both execution paths draw the same samples.
# axes - B = simulated worlds.
def assembly_sensor_stream_keys(
    seeds: ArrayLike,  # seeds = s (1) - per-world seed for the requested random process - type array-like, broadcast to (B,)
    B: int,  # B = B (1) - number of independent simulated devices - type int scalar
    stream_name: str,  # stream_name = stream (1) - named random stream - type str scalar
) -> (
    NDArray[np.uint64]  # return = key_b (1) - deterministic counter-based stream key per device - type uint64 ndarray, shape (B,)
):
    seeds = packing_world_parameter_array(seeds, B, "seeds", np.int64)
    sid = rng.helper_stream_id(stream_name)
    return np.array([rng.helper_world_stream_key(int(s), sid) for s in seeds], dtype=np.uint64)


# dtype of an unsigned ADC-code sensor channel of `bits` (int32 up to 31 bits, else int64 - mrm/core/channels).
def helper_adc_storage_type(
    bits: int,  # bits = b (bits) - converter code width - type int scalar
) -> (
    np.dtype  # return = dtype (1) - signed integer storage wide enough to preserve the unsigned codes - type np.dtype
):
    # signed channels need a spare sign bit beyond the largest unsigned ADC code.
    return np.dtype(np.int32) if int(bits) <= 31 else np.dtype(np.int64)


# find the largest DC input current before the integrator saturates.
# 16 pF, 0.5 V, and 2 us give 4 uA, below the read-off LIGHTMATTER_2026 monitor current of 15.5 uA.
# a 2 us preset therefore needs current division, a larger capacitor, or a shorter window.
def physics_integrator_full_scale_current(
    t_int_s: float = PAT2_T_INT_S,  # t_int_s = T_int (s) - integration window duration - type float scalar
    c_int_f: float = PAT2_C_INT_F,  # c_int_f = C_int (F) - charge integration capacitance - type float scalar
    v_swing_v: float = PAT2_V_REF_V,  # v_swing_v = delta_V (V) - available integrator voltage excursion - type float scalar
) -> (
    float  # return = I_FS (A) - steady current that uses the full integration voltage swing - type float scalar
):
    # full-scale charge equals capacitance times voltage swing, and current equals charge over the integration window.
    return c_int_f * v_swing_v / t_int_s


# Per-device INL bow amplitudes (B, N), uniform in [-inl, +inl] LSB, drawn from the DEVICE seed.
# the bow peaks at mid-scale with |INL| = |bow| (physics_quantize_adc_input).
# inl_lsb - scalar or (B,) spec value.
# the bow is a property of the quantizer - it is drawn per converter (key n // channels_per_adc), so the rings that share one converter (adc_mux) get the same bow - channels_per_adc = 1 gives one draw per ring (key n).
# axes - B = simulated worlds, N = rings or lanes.
def physics_device_converter_bow(
    device_seeds: ArrayLike,  # device_seeds = s (1) - per-world seed for the requested random process - type array-like, broadcast to (B,)
    N: int,  # N = N (1) - rings per device - type int scalar
    inl_lsb: ArrayLike,  # inl_lsb = b_INL (LSB) - maximum static converter bow - type array-like, broadcast to (B,)
    stream_name: str = "adc_monitor_inl",  # stream_name = stream (1) - named random stream - type str scalar
    channels_per_adc: int = 1,  # channels_per_adc = n_mux (channels) - number of rings sharing one converter - type int scalar
) -> (
    NDArray[np.float64]  # return = b_INL (LSB) - static converter bow shared by its multiplexed rings - type float64 ndarray, shape (B,N)
):
    seeds = np.atleast_1d(np.asarray(device_seeds, dtype=np.int64))
    B = seeds.size
    inl = packing_world_parameter_array(inl_lsb, B, "inl_lsb")
    keys = assembly_sensor_stream_keys(seeds, B, stream_name)
    cpa = int(channels_per_adc)
    # a converter group must serve at least one ring to define the common error draw.
    if cpa < 1:
        raise ValueError("channels_per_adc must be >= 1")
    # reserve a separate bow per ring even when adjacent channels share hardware.
    out = np.zeros((B, N))
    # draw independent converter mismatch for each simulated device.
    for b in range(B):
        # rings served by the same ADC receive the same static nonlinearity.
        for n in range(N):
            # integer division maps a ring to its converter before scaling the centered uniform draw.
            out[b, n] = inl[b] * (2.0 * rng.helper_uniform_draw(keys[b], n // cpa, 0, _SLOT_INL) - 1.0)
    return out
