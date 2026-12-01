# Translate scenario faults into ADC flags and heater register disturbances.
from __future__ import annotations

from numpy.typing import ArrayLike
from numpy.typing import NDArray
from numba import njit
import numpy as np
from mrm.plant.sensors.constants import (
    FAULT_ADC_DROP, FAULT_ADC_SATURATE, FAULT_ADC_STUCK, FAULT_DAC_GLITCH,
)
from mrm.plant.sensors.settings import (
    packing_ring_parameter_array,
)


# DAC glitch fault
# the `physics_dac_glitch_codes` fault - where fault & FAULT_DAC_GLITCH, out = clip(code + glitch_codes, lo, hi) for that tick.
# Elsewhere out = code.
# apply it to the code that LEAVES the DAC latency FIFO (an output glitch), never to the latched register (the register readback must not show it).
# codes, fault, glitch_codes (N,) (glitch may be (1,)) - lo, hi the DAC code range.
# axes - N = rings or lanes.
@njit(cache=True)
def physics_dac_glitch_row(
    codes: NDArray[np.int64],  # codes = c_cmd (codes) - unperturbed DAC commands - type int64 ndarray, shape (N,)
    fault: NDArray[np.int8],  # fault = fault (1) - hardware fault bit mask - type int8 ndarray, shape (N,)
    glitch_codes: NDArray[np.int64],  # glitch_codes = delta_c (codes) - signed fault-induced DAC code offset - type int64 ndarray, shape (N,)
    lo: int,  # lo = c_min (codes) - smallest allowed DAC code - type int scalar
    hi: int,  # hi = c_max (codes) - largest representable ADC or DAC code - type int scalar
    out: NDArray[np.int64],  # out = c_fault (codes) - resulting per-ring command codes - type int64 ndarray, shape (N,)
) -> (
    None  # return = None - write clamped DAC codes after any enabled offset fault - type None
):
    glitch_channels = glitch_codes.shape[0]
    # a code glitch affects only channels whose fault mask enables it.
    for n in range(codes.shape[0]):
        glitched_code = codes[n]
        # apply the signed code offset only while the glitch fault is active.
        if fault[n] & FAULT_DAC_GLITCH:
            # a single configured offset can be shared across all channels.
            glitched_code = glitched_code + glitch_codes[n if glitch_channels > 1 else 0]
            # a downward glitch cannot cross the lower hardware code limit.
            if glitched_code < lo:
                glitched_code = lo
            # an upward glitch cannot cross the upper hardware code limit.
            elif glitched_code > hi:
                glitched_code = hi
        out[n] = glitched_code


# Batched `physics_dac_glitch_row` ((B, N) codes and fault - glitch_codes (B|1, N|1)).
# axes - B = simulated worlds, N = rings or lanes.
@njit(cache=True)
def physics_dac_glitch_codes(
    codes: NDArray[np.int64],  # codes = c_cmd (codes) - unperturbed DAC commands - type int64 ndarray, shape (B,N)
    fault: NDArray[np.int8],  # fault = fault (1) - hardware fault bit mask - type int8 ndarray, shape (B,N)
    glitch_codes: NDArray[np.int64],  # glitch_codes = delta_c (codes) - signed fault-induced DAC code offset - type int64 ndarray, shape (B,N)
    lo: int,  # lo = c_min (codes) - smallest allowed DAC code - type int scalar
    hi: int,  # hi = c_max (codes) - largest representable ADC or DAC code - type int scalar
    out: NDArray[np.int64],  # out = c_fault (codes) - resulting per-ring command codes - type int64 ndarray, shape (B,N)
) -> (
    None  # return = None - write clamped DAC codes after any enabled offset fault - type None
):
    n_b = glitch_codes.shape[0]
    # apply each world's fault pattern to its own command row.
    for b in range(codes.shape[0]):
        # a singleton world axis shares the same glitch offsets across devices.
        physics_dac_glitch_row(codes[b], fault[b], glitch_codes[b if n_b > 1 else 0], lo, hi, out[b])


# FAULT_* mask (N,) int8 from the scenario fault signals of one world (mrm.scenarios.generators).
# fault.adc_drop, fault.adc_stuck and fault.adc_saturate are flags, on at >= 0.5 - fault.dac_glitch_codes is an additive code, on when non-zero.
# inputs (N,) float64.
# axes - N = rings or lanes.
@njit(cache=True, _nrt=False)
def packing_ring_fault_flags(
    adc_drop: NDArray[np.float64],  # adc_drop = drop (1) - dropout fault control - type float64 ndarray, shape (N,)
    adc_stuck: NDArray[np.float64],  # adc_stuck = stuck (1) - stuck conversion fault control - type float64 ndarray, shape (N,)
    adc_saturate: NDArray[np.float64],  # adc_saturate = saturate (1) - saturation fault control - type float64 ndarray, shape (N,)
    dac_glitch_codes: NDArray[np.float64],  # dac_glitch_codes = delta_c (codes) - signed fault-induced DAC code offset - type float64 ndarray, shape (N,)
    out: NDArray[np.int8],  # out = mask (1) - packed flags for dropped, stuck, saturated and glitched channels - type int8 ndarray, shape (N,)
) -> (
    None  # return = None - pack the enabled ring fault flags into the supplied output - type None
):
    # pack independent per-ring fault controls into one bit mask.
    for n in range(out.shape[0]):
        fault_bits = 0
        # a drop control at or above one half suppresses the sample.
        if adc_drop[n] >= 0.5:
            fault_bits |= FAULT_ADC_DROP
        # a stuck control at or above one half repeats the previous code.
        if adc_stuck[n] >= 0.5:
            fault_bits |= FAULT_ADC_STUCK
        # a saturation control at or above one half forces the converter rail.
        if adc_saturate[n] >= 0.5:
            fault_bits |= FAULT_ADC_SATURATE
        # either sign of a nonzero code offset activates the DAC glitch.
        if dac_glitch_codes[n] != 0.0:
            fault_bits |= FAULT_DAC_GLITCH
        out[n] = fault_bits


# (B, N) int8 FAULT_* mask from scenario fault signals (scalars, (N,), (B,) or (B, N) - see `packing_ring_fault_flags`).
# use it to turn the float scenario channels into the `fault` argument of `MonitorBank.physics_sample_monitor_tick` and `physics_dac_glitch_row`.
# axes - B = simulated worlds, N = rings or lanes.
def packing_device_fault_flags(
    B: int,  # B = B (1) - number of independent simulated devices - type int scalar
    N: int,  # N = N (1) - rings per device - type int scalar
    *,
    adc_drop: ArrayLike = 0.0,  # adc_drop = drop (1) - dropout fault control - type array-like, broadcast to (B,N)
    adc_stuck: ArrayLike = 0.0,  # adc_stuck = stuck (1) - stuck conversion fault control - type array-like, broadcast to (B,N)
    adc_saturate: ArrayLike = 0.0,  # adc_saturate = saturate (1) - saturation fault control - type array-like, broadcast to (B,N)
    dac_glitch_codes: ArrayLike = 0.0,  # dac_glitch_codes = delta_c (codes) - signed fault-induced DAC code offset - type array-like, broadcast to (B,N)
) -> (
    NDArray[np.int8]  # return = mask (1) - combined hardware fault bits by world and ring - type int8 ndarray, shape (B,N)
):
    a = [packing_ring_parameter_array(x, B, N, nm) for x, nm in ((adc_drop, "adc_drop"), (adc_stuck, "adc_stuck"),
                                            (adc_saturate, "adc_saturate"), (dac_glitch_codes, "dac_glitch_codes"))]
    out = np.zeros((B, N), np.int8)
    # build the packed hardware fault mask for each world separately.
    for b in range(B):
        packing_ring_fault_flags(a[0][b], a[1][b], a[2][b], a[3][b], out[b])
    return out
