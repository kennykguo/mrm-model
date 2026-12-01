# Prepare the typed contiguous arrays shared with the compiled engine.
from __future__ import annotations

import numpy as np
from mrm.core.timing import helper_schedule_edge_delay
from mrm.sim import kernel
from numpy.typing import ArrayLike, DTypeLike, NDArray


# copy reset controller storage into independently owned contiguous engine rows.
# axes - B = simulated worlds, C = controller buffer columns.
def packing_copy_controller_buffer(
    B: int,  # B = B (1) - number of simulated devices - type int scalar
    a: np.ndarray,  # a = buffer (field units) - parameter or state storage with one row per world - type numeric ndarray, shape (B,C)
    dtype: DTypeLike,  # dtype = dtype (1) - requested NumPy element type - type DTypeLike
) -> (
    np.ndarray  # return = buffer (field units) - writable C-contiguous storage for the engine - type numeric ndarray, shape (B,C)
):
    return np.array(a, dtype=dtype, order="C", copy=True).reshape(B, -1)


# prepare a writable controller buffer with one row per device.
# return a when its type and layout fit the engine.
# otherwise copy it to writable (B, -1) storage.
# axes - B = simulated worlds, C = controller buffer columns.
def packing_share_controller_buffer(
    B: int,  # B = B (1) - number of simulated devices - type int scalar
    a: np.ndarray,  # a = buffer (field units) - parameter or state storage with one row per world - type numeric ndarray, shape (B,C)
    dtype: DTypeLike,  # dtype = dtype (1) - requested NumPy element type - type DTypeLike
) -> (
    np.ndarray  # return = buffer (field units) - writable C-contiguous storage for the engine - type numeric ndarray, shape (B,C)
):
    ok = a.dtype == dtype and a.flags.c_contiguous and a.flags.writeable and a.ndim == 2
    # a compatible buffer can be shared while a strided or read-only buffer needs a copy.
    return a if ok else np.array(a, dtype=dtype, order="C", copy=True).reshape(B, -1)


# save the accepted thermal history for the selected worlds before other devices take another DC iteration.
# retain thermal state for the worlds selected by the (B,) mask.
# axes - B = simulated worlds, J = sample slots, N = rings or lanes.
def helper_retain_settled_worlds(
    S: kernel.KState,  # S = state (mixed units) - compiled state at the end of the current iteration - type kernel.KState
    names: tuple[str, ...],  # names = fields (1) - names of thermal buffers retained at convergence - type tuple[str, ...]
    rows: list[int],  # rows = j (1) - physical ring-state row indices selected for the snapshot - type list[int]
    kept_thermal_state: dict,  # kept_thermal_state = x_keep (mixed units) - per-field writable snapshots for each device - type dict
    kept_ring_state: NDArray[np.float64],  # kept_ring_state = r_keep (mixed units) - accepted ring rows for each world, quantity and ring - type float64 ndarray, shape (B,J,N)
    worlds: NDArray[np.bool_],  # worlds = mask (1) - devices whose current state should be retained - type bool ndarray, shape (B,)
) -> (
    None  # return = None - copy selected device states into the retained history - type None
):
    # retain every thermal state array for the selected worlds so later iterations cannot change their accepted histories.
    for name in names:
        kept_thermal_state[name][worlds] = getattr(S, name)[worlds]
    kept_ring_state[worlds] = S.ring_float[worlds][:, rows, :]


# kernel array helpers
# make a writable C-contiguous copy for a compiled argument.
# numba types include dtype, dimensions, layout, and writability.
# consistent types reuse the compiled engine.
# a read-only or strided view would require another compilation.
def packing_contiguous_kernel_array(
    a: ArrayLike,  # a = v (input units) - numeric data to prepare for the kernel - type array-like, broadcast to (...)
    dtype: DTypeLike = np.float64,  # dtype = dtype (1) - requested NumPy element type - type DTypeLike
) -> (
    np.ndarray  # return = v (input units) - writable contiguous copy at the input shape - type numeric ndarray, shape (...)
):
    return np.array(a, dtype=dtype, order="C", copy=True)


# broadcast x to (B, N) with NumPy rules, then copy for the engine.
# a one-dimensional x is per ring, length N.
# per-world values require a trailing singleton axis.
# unlike sensing/datapath _arr_bn, this helper does not interpret a length-B vector as per world.
# axes - B = simulated worlds, N = rings or lanes.
def packing_ring_parameter_matrix(
    x: ArrayLike,  # x = v (input units) - numeric data to prepare for the kernel - type array-like, broadcast to (...)
    B: int,  # B = B (1) - number of simulated devices - type int scalar
    N: int,  # N = N (1) - number of physical rings - type int scalar
    dtype: DTypeLike = np.float64,  # dtype = dtype (1) - requested NumPy element type - type DTypeLike
) -> (
    np.ndarray  # return = v (input units) - writable bank parameter values - type numeric ndarray, shape (B,N)
):
    # broadcast per-ring values over worlds before copying into writable engine memory.
    return packing_contiguous_kernel_array(np.broadcast_to(np.asarray(x, dtype=dtype), (B, N)), dtype)


# copy x as an engine argument.
# broadcast a scalar or length-one input to (B,).
# flatten other inputs first.
# a length-B vector passes through.
# other lengths pass through unchanged.
def packing_world_parameter_vector(
    x: ArrayLike,  # x = v (input units) - numeric data to prepare for the kernel - type array-like, broadcast to (...)
    B: int,  # B = B (1) - number of simulated devices - type int scalar
    dtype: DTypeLike = np.float64,  # dtype = dtype (1) - requested NumPy element type - type DTypeLike
) -> (
    np.ndarray  # return = v (input units) - contiguous flat vector with a shared scalar expanded across worlds - type numeric ndarray, shape (...)
):
    flat_values = np.asarray(x, dtype=dtype).reshape(-1)
    # expand shared settings across devices and preserve explicitly sized vectors.
    return packing_contiguous_kernel_array(np.broadcast_to(flat_values, (B,)) if flat_values.size in (1, B) else flat_values, dtype)


# reject read-only or non-contiguous arrays before compiling the engine.
# these layouts change numba's argument types and can trigger minutes of avoidable recompilation.
def validation_check_kernel_storage(
    tup: kernel.KParams | kernel.KState,  # tup = buffers (mixed units) - compiled parameter or state record - type kernel.KParams | kernel.KState
    what: str,  # what = name (1) - record label for a storage error - type str scalar
) -> (
    None  # return = None - reject incompatible mutable kernel storage - type None
):
    # inspect named fields so invalid storage can be reported at its point of entry.
    for name, value in zip(tup._fields, tup):
        # a read-only or strided buffer changes the compiled signature or prevents in-place updates.
        if isinstance(value, np.ndarray) and not (value.flags.c_contiguous and value.flags.writeable):
            raise TypeError(f"kernel argument {what}.{name} must be a writeable C-contiguous array")


# supply contiguous integer codes to the compiled action interface.
def packing_action_codes(
    a: ArrayLike,  # a = v (input units) - numeric data to prepare for the kernel - type array-like, broadcast to (...)
) -> (
    NDArray[np.int64]  # return = u (codes) - contiguous action codes preserving the supplied shape - type int64 ndarray, shape (...)
):
    return np.ascontiguousarray(a, dtype=np.int64)


# return a length-N index map, filling absent entries with -1.
# axes - N = rings or lanes.
def helper_per_ring_index(
    idx: ArrayLike,  # idx = i (1) - supplied per-ring channel indices - type array-like, broadcast to (N,)
    N: int,  # N = N (1) - number of physical rings - type int scalar
) -> (
    NDArray[np.int64]  # return = i (1) - channel index per ring with minus one for missing entries - type int64 ndarray, shape (N,)
):
    indices = np.asarray(idx, np.int64).reshape(-1)
    # a complete map already identifies a sensor index for every ring.
    if indices.size == N:
        return indices
    ring_indices = np.full(N, -1, np.int64)
    ring_indices[:indices.size] = indices[:N]
    return ring_indices


# return controller edge j's tick jitter in world b from the schedule stream.
def helper_controller_edge_jitter(
    P: kernel.KParams,  # P = params (mixed units) - engine parameters containing the schedule stream and jitter limit - type kernel.KParams
    b: int,  # b = b (1) - world index - type int scalar
    j: int,  # j = j (1) - index of the controller clock edge - type int scalar
) -> (
    int  # return = delta_k (ticks) - reproducible scheduled-edge offset - type int scalar
):
    # key edge jitter by world and edge index to make resettable schedules reproducible.
    return helper_schedule_edge_delay(P.key_sched[b], np.int64(j), np.int64(P.jitter))
