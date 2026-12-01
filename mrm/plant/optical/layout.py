# Storage types, array rows and units passed between the optical kernels.
from __future__ import annotations

import math
from typing import Annotated, NotRequired, TypeAlias, TypedDict

import numpy as np
from numpy.typing import ArrayLike, NDArray

# row and field constants identify array positions.
# their comments give the units of the stored quantities.
# out_rl uses (ring-line output row, ring, line), out_r uses (ring output row, ring), and out_l uses (line output row, line).

# phase constants and array-index cast
# 2*pi (rad) - one full phase turn.
TWO_PI = 2.0 * math.pi

# cast nonnegative array offsets to unsigned 64-bit indices to avoid negative-index checks.
_as_unsigned_array_index = np.uint64

# outputs per ring and laser line
# P_input (W) - power entering the ring after the bus segment.
RING_LINE_OUTPUT_ROW_INPUT_POWER = 0

# P_through (W) - through-port power averaged over the binary data.
RING_LINE_OUTPUT_ROW_THROUGH_POWER = 1

# P_drop (W) - clockwise drop-port power seen by the monitor, averaged over the binary data.
RING_LINE_OUTPUT_ROW_CLOCKWISE_DROP_POWER = 2

# P_add (W) - counterclockwise power leaving the add port, averaged over the binary data.
RING_LINE_OUTPUT_ROW_COUNTERCLOCKWISE_ADD_PORT_POWER = 3

# P_reflected (W) - power reflected toward the laser, averaged over the binary data.
RING_LINE_OUTPUT_ROW_REFLECTED_POWER = 4

# P_intrinsic_loss (W) - absorption, scattering, and radiation loss averaged over the binary data.
RING_LINE_OUTPUT_ROW_INTRINSIC_LOSS_POWER = 5

# P_absorbed (W) - absorbed share of intrinsic loss averaged over the binary data.
RING_LINE_OUTPUT_ROW_ABSORBED_POWER = 6

# U_clockwise (J) - clockwise stored energy averaged over the binary data.
RING_LINE_OUTPUT_ROW_CLOCKWISE_STORED_ENERGY = 7

# U_counterclockwise (J) - counterclockwise stored energy averaged over the binary data.
RING_LINE_OUTPUT_ROW_COUNTERCLOCKWISE_STORED_ENERGY = 8

# P_through,one (W) - level-one through power with the incoming data averaged.
RING_LINE_OUTPUT_ROW_LEVEL_ONE_THROUGH_POWER = 9

# P_through,zero (W) - level-zero through power with the incoming data averaged.
RING_LINE_OUTPUT_ROW_LEVEL_ZERO_THROUGH_POWER = 10

# P_drop,one (W) - clockwise drop power at data level one.
RING_LINE_OUTPUT_ROW_LEVEL_ONE_CLOCKWISE_DROP_POWER = 11

# P_drop,zero (W) - clockwise drop power at data level zero.
RING_LINE_OUTPUT_ROW_LEVEL_ZERO_CLOCKWISE_DROP_POWER = 12

# P_bus_output,one (W) - bus output with this ring at level one and other rings averaged.
RING_LINE_OUTPUT_ROW_LEVEL_ONE_BUS_OUTPUT_POWER = 13

# P_bus_output,zero (W) - bus output with this ring at level zero and other rings averaged.
RING_LINE_OUTPUT_ROW_LEVEL_ZERO_BUS_OUTPUT_POWER = 14

# dP_absorbed/dphi (W/rad) - hold input power fixed and average over the binary data.
RING_LINE_OUTPUT_ROW_ABSORBED_POWER_ROUND_TRIP_PHASE_DERIVATIVE = 15

# number of rows in the per-ring and per-line output array (1).
RING_LINE_OUTPUT_ROW_COUNT = 16

# outputs per ring, summed over laser lines
# sum(P_drop) (W) - monitor optical input summed over laser lines and averaged over the binary data.
RING_OUTPUT_ROW_TOTAL_CLOCKWISE_DROP_POWER = 0

# sum(P_absorbed) (W) - optical self-heating from all lines and directions, averaged over the binary data.
RING_OUTPUT_ROW_TOTAL_ABSORBED_POWER = 1

# sum(P_intrinsic_loss) (W) - intrinsic loss power summed over laser lines.
RING_OUTPUT_ROW_TOTAL_INTRINSIC_LOSS_POWER = 2

# sum(P_drop,one) (W) - clockwise drop power summed over laser lines at data level one.
RING_OUTPUT_ROW_LEVEL_ONE_TOTAL_CLOCKWISE_DROP_POWER = 3

# sum(P_drop,zero) (W) - clockwise drop power summed over laser lines at data level zero.
RING_OUTPUT_ROW_LEVEL_ZERO_TOTAL_CLOCKWISE_DROP_POWER = 4

# d(sum(P_absorbed))/dlambda_res (W/m) - rigid resonance shift with input power held fixed.
RING_OUTPUT_ROW_ABSORBED_POWER_RESONANCE_WAVELENGTH_DERIVATIVE = 5

# number of rows in the per-ring output array (1).
RING_OUTPUT_ROW_COUNT = 6

# outputs per laser line
# P_bus_output (W) - data-averaged power after the output bus segment.
LASER_LINE_OUTPUT_ROW_BUS_OUTPUT_POWER = 0

# 1/(1-epsilon)^2-1 (1) - relative forward-power error bound from omitted repeated reflections.
LASER_LINE_OUTPUT_ROW_FORWARD_POWER_RELATIVE_ERROR_BOUND = 1

# P_returned (W) - incoherent ring reflections arriving back at the bus input.
LASER_LINE_OUTPUT_ROW_BUS_INPUT_RETURNED_REFLECTION_POWER = 2

# number of rows in the per-line output array (1).
LASER_LINE_OUTPUT_ROW_COUNT = 3

# single-ring responses per watt of input power
# P_reflected/P_input (1) - reflected power fraction at the input port.
RING_RESPONSE_ROW_REFLECTED_POWER_FRACTION = 0

# P_through/P_input (1) - through-port power fraction.
RING_RESPONSE_ROW_THROUGH_POWER_FRACTION = 1

# P_drop/P_input (1) - clockwise drop-port power fraction seen by the monitor.
RING_RESPONSE_ROW_CLOCKWISE_DROP_POWER_FRACTION = 2

# P_add/P_input (1) - counterclockwise power fraction leaving the add port.
RING_RESPONSE_ROW_COUNTERCLOCKWISE_ADD_PORT_POWER_FRACTION = 3

# U_clockwise/P_input (J/W) - clockwise stored energy per input watt.
RING_RESPONSE_ROW_CLOCKWISE_STORED_ENERGY_PER_INPUT_POWER = 4

# U_counterclockwise/P_input (J/W) - counterclockwise stored energy per input watt.
RING_RESPONSE_ROW_COUNTERCLOCKWISE_STORED_ENERGY_PER_INPUT_POWER = 5

# P_intrinsic_loss/P_input (1) - intrinsic loss power fraction, including unabsorbed loss.
RING_RESPONSE_ROW_INTRINSIC_LOSS_POWER_FRACTION = 6

# d(P_intrinsic_loss/P_input)/dphi (1/rad) - zero unless the derivative is requested.
RING_RESPONSE_ROW_INTRINSIC_LOSS_POWER_FRACTION_ROUND_TRIP_PHASE_DERIVATIVE = 7

# number of rows in one normalized ring response (1).
RING_RESPONSE_ROW_COUNT = 8

# complex field workspace rows
# p = exp(-(xi+i*phi)/4) (1) - quarter-ring field attenuation and phase rotation.
COMPLEX_WORKSPACE_ROW_QUARTER_RING_FIELD_PROPAGATION_FACTOR = 0

# 1/p (1) - inverse quarter-ring field propagation factor.
COMPLEX_WORKSPACE_ROW_INVERSE_QUARTER_RING_FIELD_PROPAGATION_FACTOR = 1

# rho (1) - each scatterer's complex field reflection coefficient.
COMPLEX_WORKSPACE_ROW_SCATTERER_FIELD_REFLECTION_COEFFICIENT = 2

# drho/dphi (1/rad) - field reflection derivative with respect to round-trip phase.
COMPLEX_WORKSPACE_ROW_SCATTERER_FIELD_REFLECTION_ROUND_TRIP_PHASE_DERIVATIVE = 3

# u (sqrt(W)) - clockwise travelling field amplitude at the current stage.
COMPLEX_WORKSPACE_ROW_CLOCKWISE_FIELD_AMPLITUDE = 4

# v (sqrt(W)) - counterclockwise travelling field amplitude at the current stage.
COMPLEX_WORKSPACE_ROW_COUNTERCLOCKWISE_FIELD_AMPLITUDE = 5

# du/dphi (sqrt(W)/rad) - clockwise field derivative with respect to round-trip phase.
COMPLEX_WORKSPACE_ROW_CLOCKWISE_FIELD_AMPLITUDE_ROUND_TRIP_PHASE_DERIVATIVE = 6

# dv/dphi (sqrt(W)/rad) - counterclockwise field derivative with respect to round-trip phase.
COMPLEX_WORKSPACE_ROW_COUNTERCLOCKWISE_FIELD_AMPLITUDE_ROUND_TRIP_PHASE_DERIVATIVE = 7

# number of rows in the complex field workspace (1).
COMPLEX_WORKSPACE_ROW_COUNT = 8

# real workspace rows and response blocks
# xi = -ln(a_rt) (1) - round-trip field attenuation exponent.
REAL_WORKSPACE_ROW_ROUND_TRIP_FIELD_LOSS_EXPONENT = 0

# t_th = sqrt(1-K_th^2) (1) - through-coupler field self-coupling coefficient.
REAL_WORKSPACE_ROW_THROUGH_COUPLER_FIELD_SELF_COUPLING = 1

# k_th = sqrt(K_th^2) (1) - through-coupler field cross-coupling coefficient.
REAL_WORKSPACE_ROW_THROUGH_COUPLER_FIELD_CROSS_COUPLING = 2

# t_drop = sqrt(1-K_drop^2) (1) - drop-coupler field self-coupling coefficient.
REAL_WORKSPACE_ROW_DROP_COUPLER_FIELD_SELF_COUPLING = 3

# k_drop = sqrt(K_drop^2) (1) - drop-coupler field cross-coupling coefficient.
REAL_WORKSPACE_ROW_DROP_COUPLER_FIELD_CROSS_COUPLING = 4

# 1/tau = 1/sqrt(1-|rho|^2) (1) - inverse scatterer field transmission.
REAL_WORKSPACE_ROW_INVERSE_SCATTERER_FIELD_TRANSMISSION = 5

# d(1/tau)/dphi (1/rad) - inverse field transmission derivative with respect to round-trip phase.
REAL_WORKSPACE_ROW_INVERSE_SCATTERER_FIELD_TRANSMISSION_ROUND_TRIP_PHASE_DERIVATIVE = 6

# sum(|u|^2) (W) - clockwise power entering the quarter-ring segments.
REAL_WORKSPACE_ROW_CLOCKWISE_SEGMENT_INPUT_POWER_SUM = 7

# sum(|v|^2) (W) - counterclockwise power entering the quarter-ring segments.
REAL_WORKSPACE_ROW_COUNTERCLOCKWISE_SEGMENT_INPUT_POWER_SUM = 8

# d(sum(|u|^2))/dphi (W/rad) - round-trip phase derivative of the clockwise segment power sum.
REAL_WORKSPACE_ROW_CLOCKWISE_SEGMENT_INPUT_POWER_SUM_ROUND_TRIP_PHASE_DERIVATIVE = 9

# d(sum(|v|^2))/dphi (W/rad) - round-trip phase derivative of the counterclockwise segment power sum.
REAL_WORKSPACE_ROW_COUNTERCLOCKWISE_SEGMENT_INPUT_POWER_SUM_ROUND_TRIP_PHASE_DERIVATIVE = 10

# first row of the data-level-zero response block (1).
REAL_WORKSPACE_LEVEL_ZERO_RESPONSE_START_ROW = 11

# first row of the data-level-one response block (1).
REAL_WORKSPACE_LEVEL_ONE_RESPONSE_START_ROW = (
    REAL_WORKSPACE_LEVEL_ZERO_RESPONSE_START_ROW + RING_RESPONSE_ROW_COUNT
)

# number of rows in the real workspace, including both response blocks (1).
REAL_WORKSPACE_ROW_COUNT = REAL_WORKSPACE_LEVEL_ONE_RESPONSE_START_ROW + RING_RESPONSE_ROW_COUNT

# verified range for optical power bounds
# max|r_b| (1) - verified backscatter range for the absorption power bounds.
MAX_ROUND_TRIP_BACKSCATTER_FOR_VERIFIED_POWER_BOUNDS = 1.0

# self-heating integer header fields
# N (1) - number of rings.
SELF_HEATING_HEADER_INDEX_RING_COUNT = 0

# L (1) - number of laser lines.
SELF_HEATING_HEADER_INDEX_LASER_LINE_COUNT = 1

# M_backscatter (1) - number of stored backscatter orders.
SELF_HEATING_HEADER_INDEX_BACKSCATTER_ORDER_COUNT = 2

# enabled (1) - evaluate and average both binary data levels.
SELF_HEATING_HEADER_INDEX_TWO_DATA_LEVELS_FLAG = 3

# reserved (1) - must remain zero for exact optics.
SELF_HEATING_HEADER_INDEX_RESERVED_MODEL_FLAG = 4

# reserved (1) - unused legacy mode-order count.
SELF_HEATING_HEADER_INDEX_RESERVED_MODE_ORDER_COUNT = 5

# enabled (1) - write absorbed-power phase and resonance-wavelength derivatives on commit.
SELF_HEATING_HEADER_INDEX_COMMIT_OPTICAL_DERIVATIVES_FLAG = 6

# offset (1) - start of the bus input power block in the packed real array.
SELF_HEATING_HEADER_INDEX_BUS_INPUT_POWER_OFFSET = 7

# offset (1) - start of the current ring input power block in the packed real array.
SELF_HEATING_HEADER_INDEX_CURRENT_RING_INPUT_POWER_OFFSET = 8

# offset (1) - start of the output bus segment transmission in the packed real array.
SELF_HEATING_HEADER_INDEX_BUS_OUTPUT_SEGMENT_TRANSMISSION_OFFSET = 9

# offset (1) - start of the per-ring parameter block in the packed real array.
SELF_HEATING_HEADER_INDEX_RING_PARAMETER_BLOCK_OFFSET = 10

# offset (1) - start of the per-ring and per-line parameter block in the packed real array.
SELF_HEATING_HEADER_INDEX_RING_LINE_PARAMETER_BLOCK_OFFSET = 11

# offset (1) - start of the complex backscatter coefficient block in the packed real array.
SELF_HEATING_HEADER_INDEX_BACKSCATTER_COEFFICIENTS_OFFSET = 12

# offset (1) - start of the per-ring and per-line outputs in the packed real array.
SELF_HEATING_HEADER_INDEX_RING_LINE_OUTPUTS_OFFSET = 13

# offset (1) - start of the per-ring outputs in the packed real array.
SELF_HEATING_HEADER_INDEX_RING_OUTPUTS_OFFSET = 14

# offset (1) - start of the per-line outputs in the packed real array.
SELF_HEATING_HEADER_INDEX_LASER_LINE_OUTPUTS_OFFSET = 15

# offset (1) - start of the complex field workspace in the packed real array.
SELF_HEATING_HEADER_INDEX_COMPLEX_WORKSPACE_OFFSET = 16

# offset (1) - start of the real workspace in the packed real array.
SELF_HEATING_HEADER_INDEX_REAL_WORKSPACE_OFFSET = 17

# offset (1) - start of the coupler cache in the packed real array.
SELF_HEATING_HEADER_INDEX_COUPLER_CACHE_OFFSET = 18

# reserved offset (1) - retired Airy cache block retained for packed-layout compatibility.
SELF_HEATING_HEADER_INDEX_AIRY_CACHE_OFFSET = 19

# offset (1) - start of the no-backscatter flags followed by the round-trip loss cache in the packed real array.
SELF_HEATING_HEADER_INDEX_NO_BACKSCATTER_FLAGS_OFFSET = 20

# offset (1) - start of the last evaluation cache followed by evaluation metadata in the packed real array.
SELF_HEATING_HEADER_INDEX_LAST_EVALUATION_CACHE_OFFSET = 21

# offset (1) - start of the far-line hold cache in the packed real array.
SELF_HEATING_HEADER_INDEX_FAR_LINE_CACHE_OFFSET = 22

# enabled (1) - allow first-order holds of far-detuned laser lines.
SELF_HEATING_HEADER_INDEX_FAR_LINE_HOLD_ENABLED_FLAG = 23

# field count (1) - bus order and per-ring bus positions follow this fixed header.
SELF_HEATING_HEADER_FIXED_FIELD_COUNT = 24

# self-heating rows per ring
# T_bus_segment (1) - power transmission of the bus segment before the ring.
SELF_HEATING_RING_ROW_BUS_SEGMENT_POWER_TRANSMISSION = 0

# Pr(bit=1) (1) - fraction of binary ones.
SELF_HEATING_RING_ROW_PROBABILITY_OF_ONE = 1

# T_reference (K) - reference temperature of the phase rows.
SELF_HEATING_RING_ROW_REFERENCE_TEMPERATURE = 2

# dlambda_res/dT (m/K) - thermal tuning slope at the reference temperature.
SELF_HEATING_RING_ROW_REFERENCE_THERMAL_TUNING_SLOPE = 3

# beta (1/K) - relative curvature of the thermal tuning law.
SELF_HEATING_RING_ROW_RELATIVE_THERMAL_TUNING_CURVATURE = 4

# number of self-heating parameter rows per ring (1).
SELF_HEATING_RING_ROW_COUNT = 5

# self-heating rows per ring and laser line
# phi_zero,reference (rad) - level-zero reference round-trip phase before coupler phase.
SELF_HEATING_RING_LINE_ROW_LEVEL_ZERO_REFERENCE_ROUND_TRIP_PHASE = 0

# phi_one,reference (rad) - level-one reference round-trip phase before coupler phase.
SELF_HEATING_RING_LINE_ROW_LEVEL_ONE_REFERENCE_ROUND_TRIP_PHASE = 1

# phi_zero (rad) - level-zero round-trip phase at the trial or committed temperature.
SELF_HEATING_RING_LINE_ROW_LEVEL_ZERO_CURRENT_ROUND_TRIP_PHASE = 2

# phi_one (rad) - level-one round-trip phase at the trial or committed temperature.
SELF_HEATING_RING_LINE_ROW_LEVEL_ONE_CURRENT_ROUND_TRIP_PHASE = 3

# a_zero (1) - retained round-trip field amplitude at data level zero.
SELF_HEATING_RING_LINE_ROW_LEVEL_ZERO_ROUND_TRIP_FIELD_TRANSMISSION = 4

# a_one (1) - retained round-trip field amplitude at data level one.
SELF_HEATING_RING_LINE_ROW_LEVEL_ONE_ROUND_TRIP_FIELD_TRANSMISSION = 5

# eta_zero (1) - absorbed share of intrinsic loss at data level zero.
SELF_HEATING_RING_LINE_ROW_LEVEL_ZERO_ABSORBED_SHARE_OF_INTRINSIC_LOSS = 6

# eta_one (1) - absorbed share of intrinsic loss at data level one.
SELF_HEATING_RING_LINE_ROW_LEVEL_ONE_ABSORBED_SHARE_OF_INTRINSIC_LOSS = 7

# psi (rad) - ring-side coupler phase.
SELF_HEATING_RING_LINE_ROW_COUPLER_PHASE = 8

# K_through^2 (1) - through-coupler power coupling at this laser line.
SELF_HEATING_RING_LINE_ROW_THROUGH_COUPLER_POWER_COUPLING = 9

# K_drop^2 (1) - drop-coupler power coupling at this laser line.
SELF_HEATING_RING_LINE_ROW_DROP_COUPLER_POWER_COUPLING = 10

# T_round_trip (s) - round-trip group delay.
SELF_HEATING_RING_LINE_ROW_ROUND_TRIP_GROUP_DELAY = 11

# dphi/dlambda_res (rad/m) - round-trip phase derivative for a resonance wavelength shift.
SELF_HEATING_RING_LINE_ROW_PHASE_RESONANCE_WAVELENGTH_DERIVATIVE = 12

# number of self-heating parameter rows per ring and laser line (1).
SELF_HEATING_RING_LINE_ROW_COUNT = 13

# shared views returned by packing_view_self_heating_optical_state
# p_in (L,) - power per line at the bus input (W)
SELF_HEATING_VIEW_INDEX_BUS_INPUT_POWER = 0

# bus_t2 (N,) - power transmission of the bus segment before each ring (1)
SELF_HEATING_VIEW_INDEX_BUS_SEGMENT_POWER_TRANSMISSION = 1

# bus_t2_out (1,) - transmission of the segment after the last ring (1)
SELF_HEATING_VIEW_INDEX_BUS_OUTPUT_SEGMENT_POWER_TRANSMISSION = 2

# p1 (N,) - ones density (1)
SELF_HEATING_VIEW_INDEX_PROBABILITY_OF_ONE = 3

# phi0_ref (N, L) - round-trip phase at T_ref, level 0 (rad)
SELF_HEATING_VIEW_INDEX_LEVEL_ZERO_REFERENCE_ROUND_TRIP_PHASE = 4

# phi1_ref (N, L) - same, level 1 (rad)
SELF_HEATING_VIEW_INDEX_LEVEL_ONE_REFERENCE_ROUND_TRIP_PHASE = 5

# phi0 (N, L) - phase at the trial / committed temperature, level 0 (rad)
SELF_HEATING_VIEW_INDEX_LEVEL_ZERO_CURRENT_ROUND_TRIP_PHASE = 6

# phi1 (N, L) - same, level 1 (rad)
SELF_HEATING_VIEW_INDEX_LEVEL_ONE_CURRENT_ROUND_TRIP_PHASE = 7

# a0 (N, L) - round-trip amplitude, level 0 (1)
SELF_HEATING_VIEW_INDEX_LEVEL_ZERO_ROUND_TRIP_FIELD_TRANSMISSION = 8

# a1 (N, L) - round-trip amplitude, level 1 (1)
SELF_HEATING_VIEW_INDEX_LEVEL_ONE_ROUND_TRIP_FIELD_TRANSMISSION = 9

# eta0 (N, L) - heat fraction, level 0 (1)
SELF_HEATING_VIEW_INDEX_LEVEL_ZERO_ABSORBED_SHARE_OF_INTRINSIC_LOSS = 10

# eta1 (N, L) - heat fraction, level 1 (1)
SELF_HEATING_VIEW_INDEX_LEVEL_ONE_ABSORBED_SHARE_OF_INTRINSIC_LOSS = 11

# psi (N, L) - ring-side coupler phase (rad)
SELF_HEATING_VIEW_INDEX_COUPLER_PHASE = 12

# k2_th (N, L) - power coupling K^2 of the through coupler at the line (1)
SELF_HEATING_VIEW_INDEX_THROUGH_COUPLER_POWER_COUPLING = 13

# k2_dr (N, L) - power coupling K^2 of the drop coupler at the line (1)
SELF_HEATING_VIEW_INDEX_DROP_COUPLER_POWER_COUPLING = 14

# t_rt (N, L) - round-trip group delay (s)
SELF_HEATING_VIEW_INDEX_ROUND_TRIP_GROUP_DELAY = 15

# dphi_dlamres (N, L) - d phi / d lambda_res (rad/m)
SELF_HEATING_VIEW_INDEX_PHASE_RESONANCE_WAVELENGTH_DERIVATIVE = 16

# t_ref (N,) - reference temperature of the phase rows (K)
SELF_HEATING_VIEW_INDEX_REFERENCE_TEMPERATURE = 17

# s0 (N,) - d lambda_res / dT at T_ref (m/K)
SELF_HEATING_VIEW_INDEX_REFERENCE_THERMAL_TUNING_SLOPE = 18

# beta (N,) - relative curvature of the thermo-optic law (1/K)
SELF_HEATING_VIEW_INDEX_RELATIVE_THERMAL_TUNING_CURVATURE = 19

# rb (N, M_b) complex - backscatter per order (1)
SELF_HEATING_VIEW_INDEX_ROUND_TRIP_BACKSCATTER_COEFFICIENTS = 20

# p_cur (L,) - walk state, input power of the ring being solved (W)
SELF_HEATING_VIEW_INDEX_CURRENT_RING_INPUT_POWER = 21

# ring and line output array (mixed units) - rows use the ring-line output indices.
SELF_HEATING_VIEW_INDEX_RING_LINE_OUTPUTS = 22

# ring output array (mixed units) - rows use the per-ring output indices.
SELF_HEATING_VIEW_INDEX_RING_OUTPUTS = 23

# laser-line output array (mixed units) - rows use the per-line output indices.
SELF_HEATING_VIEW_INDEX_LASER_LINE_OUTPUTS = 24

# complex workspace (mixed units) - fields use the complex-workspace row indices.
SELF_HEATING_VIEW_INDEX_COMPLEX_WORKSPACE = 25

# real workspace (mixed units) - fields use the real-workspace row indices.
SELF_HEATING_VIEW_INDEX_REAL_WORKSPACE = 26

# ring indices in bus order (1).
SELF_HEATING_VIEW_INDEX_RING_INDICES_IN_BUS_ORDER = 27

# bus position of each ring (1).
SELF_HEATING_VIEW_INDEX_BUS_POSITIONS_BY_RING = 28

# stable field names in shared-view tuple order for existing interfaces.
SELF_HEATING_VIEW_FIELD_NAMES = (
    "p_in",
    "bus_t2",
    "bus_t2_out",
    "p1",
    "phi0r",
    "phi1r",
    "phi0",
    "phi1",
    "a0",
    "a1",
    "e0",
    "e1",
    "psi",
    "k2t",
    "k2d",
    "trt",
    "dpl",
    "tref",
    "s0",
    "beta",
    "rb",
    "p_cur",
    "out_rl",
    "out_r",
    "out_l",
    "cw",
    "fw",
    "bus_order",
    "bus_pos",
)

# number of fields in one coupler cache entry (1).
COUPLER_CACHE_FIELD_COUNT = 8

# reserved size (1) - retained for packed-layout compatibility.
AIRY_CACHE_FIELD_COUNT = 13

# last optical evaluation cache fields
# cos of the evaluated phase (1)
LAST_EVALUATION_CACHE_FIELD_TOTAL_PHASE_COSINE = 0

# 1/den (1)
LAST_EVALUATION_CACHE_FIELD_INVERSE_RESONANCE_DENOMINATOR = 1

# |u(0+)|^2 = k1^2/den, circulating power per watt in (1)
LAST_EVALUATION_CACHE_FIELD_CIRCULATING_POWER_RATIO = 2

# loss per watt in (1)
LAST_EVALUATION_CACHE_FIELD_INTRINSIC_LOSS_POWER_FRACTION = 3

# d(loss per watt)/d phi (1/rad)
LAST_EVALUATION_CACHE_FIELD_INTRINSIC_LOSS_FRACTION_ROUND_TRIP_PHASE_DERIVATIVE = 4

# number of response fields per data level and laser line in the last evaluation cache (1).
LAST_EVALUATION_CACHE_FIELD_COUNT = 5

# last optical evaluation metadata
# last ring index (1) - minus one means no cached evaluation.
LAST_EVALUATION_METADATA_FIELD_RING_INDEX = 0

# T_last (K) - ring temperature at the last optical evaluation.
LAST_EVALUATION_METADATA_FIELD_TEMPERATURE = 1

# Delta_lambda_last (m) - resonance shift at the last optical evaluation.
LAST_EVALUATION_METADATA_FIELD_RESONANCE_WAVELENGTH_SHIFT = 2

# number of metadata fields after the last evaluation response blocks (1).
LAST_EVALUATION_METADATA_FIELD_COUNT = 3

# number of round-trip loss cache fields per data level (1).
ROUND_TRIP_LOSS_CACHE_FIELD_COUNT_PER_DATA_LEVEL = 4

# number of round-trip loss cache fields for both data levels (1).
ROUND_TRIP_LOSS_CACHE_TOTAL_FIELD_COUNT = 2 * ROUND_TRIP_LOSS_CACHE_FIELD_COUNT_PER_DATA_LEVEL

# number of fields in one far-line hold cache entry (1).
FAR_LINE_CACHE_FIELD_COUNT = 19

# array type aliases describe storage precision and dimensions.
# shape metadata describes array dimensions.
# runtime guards enforce workspace dtype and capacity.
Float64Array: TypeAlias = NDArray[np.float64]

Complex128Array: TypeAlias = NDArray[np.complex128]

Float64Vector: TypeAlias = Annotated[np.ndarray[tuple[int], np.dtype[np.float64]], "shape (length,)"]

Float64Matrix: TypeAlias = Annotated[np.ndarray[tuple[int, int], np.dtype[np.float64]], "shape (rows, columns)"]

Float64Tensor: TypeAlias = Annotated[np.ndarray[tuple[int, int, int], np.dtype[np.float64]], "shape (rows, rings, lines)"]

Complex128Vector: TypeAlias = Annotated[np.ndarray[tuple[int], np.dtype[np.complex128]], "shape (length,)"]

Complex128Matrix: TypeAlias = Annotated[np.ndarray[tuple[int, int], np.dtype[np.complex128]], "shape (rows, columns)"]

Int64Vector: TypeAlias = Annotated[np.ndarray[tuple[int], np.dtype[np.int64]], "shape (length,)"]

RealValue: TypeAlias = float | np.floating | NDArray[np.floating]

ComplexValue: TypeAlias = complex | np.complexfloating | NDArray[np.complexfloating]

NumericValue: TypeAlias = int | float | complex | np.number | NDArray[np.number]

NumericArray: TypeAlias = NDArray[np.generic]

ComplexWorkspace: TypeAlias = Annotated[Complex128Matrix, "capacity (COMPLEX_WORKSPACE_ROW_COUNT, line_count)"]

RealWorkspace: TypeAlias = Annotated[Float64Matrix, "capacity (REAL_WORKSPACE_ROW_COUNT, line_count)"]

RingResponseBlock: TypeAlias = Annotated[Float64Matrix, "capacity (RING_RESPONSE_ROW_COUNT, line_count)"]

RingLineOutputs: TypeAlias = Annotated[Float64Tensor, "shape (RING_LINE_OUTPUT_ROW_COUNT, ring_count, line_count)"]

RingOutputs: TypeAlias = Annotated[Float64Matrix, "shape (RING_OUTPUT_ROW_COUNT, ring_count)"]

LaserLineOutputs: TypeAlias = Annotated[Float64Matrix, "shape (LASER_LINE_OUTPUT_ROW_COUNT, line_count)"]

PackedOpticalValues: TypeAlias = Annotated[Float64Vector, "mixed-unit values, workspaces, caches, and outputs"]

PackedOpticalIndices: TypeAlias = Annotated[Int64Vector, "integer header fields, offsets, and bus ordering"]

EnergyDecayRates: TypeAlias = tuple[
    RealValue,
    RealValue,
    RealValue,
]

EnergyDecayRatesWithBackscatter: TypeAlias = tuple[
    RealValue,
    RealValue,
    RealValue,
    ComplexValue,
]

OpticalPowerAndDerivative: TypeAlias = tuple[
    float,
    float,
]

RingFieldSolution: TypeAlias = tuple[
    complex,
    complex,
    complex,
    complex,
    float,
    float,
    float,
]

RingFieldSolutionWithDerivatives: TypeAlias = tuple[
    complex,
    complex,
    complex,
    complex,
    float,
    float,
    float,
    float,
    float,
    float,
]

WorkspaceBuffers: TypeAlias = tuple[
    ComplexWorkspace,
    RealWorkspace,
    Float64Vector,
]

BusOutputBuffers: TypeAlias = tuple[
    RingLineOutputs,
    RingOutputs,
    LaserLineOutputs,
]

SelfHeatingInputViews: TypeAlias = tuple[
    Float64Vector,
    Float64Vector,
    Float64Matrix,
    Float64Tensor,
    Complex128Matrix,
    ComplexWorkspace,
    RealWorkspace,
]

SelfHeatingOutputViews: TypeAlias = BusOutputBuffers

# tuple positions match SELF_HEATING_VIEW_FIELD_NAMES and SELF_HEATING_VIEW_INDEX_*.
SelfHeatingViews: TypeAlias = tuple[
    Float64Vector,
    Float64Vector,
    Float64Vector,
    Float64Vector,
    Float64Matrix,
    Float64Matrix,
    Float64Matrix,
    Float64Matrix,
    Float64Matrix,
    Float64Matrix,
    Float64Matrix,
    Float64Matrix,
    Float64Matrix,
    Float64Matrix,
    Float64Matrix,
    Float64Matrix,
    Float64Matrix,
    Float64Vector,
    Float64Vector,
    Float64Vector,
    Complex128Matrix,
    Float64Vector,
    RingLineOutputs,
    RingOutputs,
    LaserLineOutputs,
    ComplexWorkspace,
    RealWorkspace,
    Int64Vector,
    Int64Vector,
]

# return order follows the output contract of _validation_check_and_broadcast_bus_inputs.
ValidatedBusInputs: TypeAlias = tuple[
    Float64Vector,
    Int64Vector,
    Float64Vector,
    float,
    Float64Vector,
    Float64Matrix,
    Float64Matrix,
    Float64Matrix,
    Float64Matrix,
    Float64Matrix,
    Float64Matrix,
    Float64Matrix,
    Float64Matrix,
    Float64Matrix,
    Float64Matrix,
    Complex128Matrix,
    bool,
]

# binary data uses one required probability array and optional level-one optical inputs.
class BinaryDataLevels(TypedDict):
    p1: ArrayLike
    phi1: NotRequired[ArrayLike]
    a1: NotRequired[ArrayLike]
    eta1: NotRequired[ArrayLike]
