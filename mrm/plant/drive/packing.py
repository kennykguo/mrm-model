# Prepare per-world and per-ring converter parameters and their hardware timing.
from __future__ import annotations

from numpy.typing import ArrayLike
from numpy.typing import DTypeLike
from numpy.typing import NDArray
import math
import numpy as np
from mrm.core.timing import validation_rate_period_ticks
from mrm.core.timing import validation_duration_ticks
from mrm.plant.drive.constants import (
    DRIVER_LAWS, LAW_CURRENT, LAW_POWER, LAW_VOLTAGE,
)


# Python API
# return a contiguous float64 parameter array that broadcasts to (B, N).
# a scalar becomes (1, 1).
# a 1-D array with N entries is per ring.
# a vector of length B supplies one value per world if its length differs from N.
# when B == N, pass a 2-D array to specify a world axis.
# name labels errors.
# axes - B = simulated worlds, N = rings or lanes.
def packing_ring_parameters(
    x: ArrayLike,  # x = x (parameter units) - values to arrange for the hardware kernel - type array-like, broadcast to (B,N)
    B: int,  # B = B (1) - number of independent simulated devices - type int scalar
    N: int,  # N = N (1) - rings per device - type int scalar
    name: str,  # name = name (1) - parameter name used in diagnostics - type str scalar
) -> (
    NDArray[np.float64]  # return = x (parameter units) - contiguous parameters with singleton axes retained when shared - type float64 ndarray, shape (1|B,1|N)
):
    parameter_array = np.asarray(x, dtype=np.float64)
    # a scalar represents one shared device and ring entry.
    if parameter_array.ndim == 0:
        parameter_array = parameter_array.reshape(1, 1)
    elif parameter_array.ndim == 1:
        # a ring-length vector broadcasts across devices while a world vector broadcasts across rings.
        parameter_array = (
            parameter_array.reshape(1, -1) if parameter_array.shape[0] == N else parameter_array.reshape(-1, 1)
        )
    # incompatible axes cannot select the intended device and ring.
    if parameter_array.ndim != 2 or parameter_array.shape[0] not in (1, B) or parameter_array.shape[1] not in (1, N):
        raise ValueError(f"{name}: shape {np.shape(x)} does not broadcast to (B={B}, N={N})")
    return np.ascontiguousarray(parameter_array)


# return a contiguous per-world parameter array with shape (1,) or (B,).
# axes - B = simulated worlds, N = rings or lanes.
def packing_world_parameters(
    x: ArrayLike,  # x = x (parameter units) - values to arrange for the hardware kernel - type array-like, broadcast to (B,N)
    B: int,  # B = B (1) - number of independent simulated devices - type int scalar
    name: str,  # name = name (1) - parameter name used in diagnostics - type str scalar
    dtype: DTypeLike = np.float64,  # dtype = dtype (1) - requested numerical storage type - type DTypeLike
) -> (
    np.ndarray  # return = x (parameter units) - contiguous shared or per-world parameters in the requested dtype - type numeric ndarray, shape (1|B,)
):
    parameter_array = np.atleast_1d(np.asarray(x, dtype=dtype))
    # every device must have a value or use the one shared setting.
    if parameter_array.ndim != 1 or parameter_array.shape[0] not in (1, B):
        raise ValueError(f"{name}: shape {np.shape(x)} is not scalar or (B={B},)")
    return np.ascontiguousarray(parameter_array)


# convert hardware latencies or periods in s to whole simulation ticks.
# use the shared validation_duration_ticks tolerance.
# reject negative, non-finite, or fractional tick counts.
# name identifies the configuration key in TimingError, which is a ValueError.
# axes - B = simulated worlds.
def helper_whole_delay_ticks(
    seconds: ArrayLike,  # seconds = d (s) - hardware delay or queue allocation horizon - type array-like, broadcast to (B,)
    dt_s: float,  # dt_s = dt (s) - duration of one plant tick - type float scalar
    name: str,  # name = name (1) - parameter name used in diagnostics - type str scalar
) -> (
    NDArray[np.int64]  # return = d (ticks) - whole tick delays preserving the promoted input shape - type int64 ndarray, shape (...)
):
    latencies_s = np.atleast_1d(np.asarray(seconds, dtype=np.float64))
    return np.array([validation_duration_ticks(float(x), dt_s, name) for x in latencies_s.reshape(-1)],
        dtype=np.int64).reshape(latencies_s.shape)


# Period of an update rate (Hz) in whole ticks (>= 1), by mrm.core.timing.validation_rate_period_ticks - inf -> 1.
def helper_update_period_ticks(
    rate_hz: float,  # rate_hz = f_update (Hz) - maximum converter update rate - type float scalar
    dt_s: float,  # dt_s = dt (s) - duration of one plant tick - type float scalar
    name: str,  # name = name (1) - parameter name used in diagnostics - type str scalar
) -> (
    int  # return = n_update (ticks) - minimum interval between register writes - type int scalar
):
    f = float(rate_hz)
    # an unlimited update rate permits one new register value per tick.
    if math.isinf(f) and f > 0:
        return 1
    return validation_rate_period_ticks(f, dt_s, name)


# each world's driver law needs a finite, positive full scale for every ring (0 * inf would give NaN power).
# axes - B = simulated worlds, N = rings or lanes.
def validation_driver_full_scales(
    law_codes: NDArray[np.int64],  # law_codes = law (1) - drive law for each device - type int64 ndarray, shape (B,)
    B: int,  # B = B (1) - number of independent simulated devices - type int scalar
    N: int,  # N = N (1) - rings per device - type int scalar
    v_fs: NDArray[np.float64],  # v_fs = V_FS (V) - full-scale drive voltage - type float64 ndarray, shape (B,N)
    i_fs: NDArray[np.float64],  # i_fs = I_FS (A) - full-scale drive current - type float64 ndarray, shape (B,N)
    p_fs: NDArray[np.float64],  # p_fs = P_FS (W) - full-scale regulated power - type float64 ndarray, shape (B,N)
) -> (
    None  # return = None - raise on a missing or nonphysical scale for the selected drive law - type None
):
    need = {LAW_VOLTAGE: ("v_full_scale_v", v_fs),
            LAW_CURRENT: ("i_full_scale_a", i_fs), LAW_POWER: ("p_full_scale_w", p_fs)}
    # each device must have a positive calibrated full scale for its selected drive law.
    for b in range(B):
        # voltage, current and power laws require different physical full-scale quantities.
        lc = int(law_codes[min(b, law_codes.shape[0] - 1)])
        # only registered laws define a physical full scale.
        if lc not in need:
            raise ValueError(f"unknown heater drive law {lc}")
        name, arr = need[lc]
        # a single calibration row supplies every world when the full scale is shared.
        row = arr[min(b, arr.shape[0] - 1)]
        # division by a missing or nonpositive active scale cannot yield a physical drive.
        if not np.all(np.isfinite(row) & (row > 0)):
            law_name = {v: k for k, v in DRIVER_LAWS.items()}[lc]
            # an invalid active scale prevents conversion from normalized code to physical output.
            raise ValueError(f"driver law {law_name!r} of world {b} needs a finite, positive {name} (got {row})")


# return contiguous DAC bit-weight errors in LSB with shape (1|B, 1|N, >= n_bits).
# None supplies zeros for an ideal DAC.
# leading singleton axes allow shared errors.
# axes - B = simulated worlds, K = DAC bit weights, N = rings or lanes.
def packing_dac_bit_errors(
    bit_err_lsb: ArrayLike,  # bit_err_lsb = epsilon_j (LSB) - DAC mismatch by bit with optional device and ring axes - type array-like, broadcast to (B,N,K)
    B: int,  # B = B (1) - number of independent simulated devices - type int scalar
    N: int,  # N = N (1) - rings per device - type int scalar
    n_bits: int,  # n_bits = n_bit (bits) - converter resolution - type int scalar
    name: str,  # name = name (1) - parameter name used in diagnostics - type str scalar
) -> (
    NDArray[np.float64]  # return = epsilon_j (LSB) - bit-weight errors with shared or independent world and ring axes - type float64 ndarray, shape (B,N,K)
):
    # an omitted mismatch model gives ideal binary weights.
    if bit_err_lsb is None:
        return np.zeros((1, 1, max(n_bits, 1)))
    a = np.asarray(bit_err_lsb, dtype=np.float64)
    # prepend singleton axes to share a bit error vector across devices and rings.
    while a.ndim < 3:
        a = a[None]
    # each active bit needs a weight and each leading axis must match or broadcast.
    if a.shape[0] not in (1, B) or a.shape[1] not in (1, N) or a.shape[2] < n_bits:
        raise ValueError(f"{name}: shape {a.shape} must be (1|B, 1|N, >= {n_bits})")
    return np.ascontiguousarray(a)
