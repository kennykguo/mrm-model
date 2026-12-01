# Propagate a bank spectrum from laser input to power at each port and heat in each ring.
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, DTypeLike

from mrm.plant.optical.bus_power import (
    physics_propagate_bus_optical_power_into_output_buffers,
)
from mrm.plant.optical.layout import (
    LASER_LINE_OUTPUT_ROW_BUS_INPUT_RETURNED_REFLECTION_POWER,
    LASER_LINE_OUTPUT_ROW_BUS_OUTPUT_POWER,
    LASER_LINE_OUTPUT_ROW_FORWARD_POWER_RELATIVE_ERROR_BOUND,
    RING_LINE_OUTPUT_ROW_ABSORBED_POWER,
    RING_LINE_OUTPUT_ROW_ABSORBED_POWER_ROUND_TRIP_PHASE_DERIVATIVE,
    RING_LINE_OUTPUT_ROW_CLOCKWISE_DROP_POWER,
    RING_LINE_OUTPUT_ROW_CLOCKWISE_STORED_ENERGY,
    RING_LINE_OUTPUT_ROW_COUNTERCLOCKWISE_ADD_PORT_POWER,
    RING_LINE_OUTPUT_ROW_COUNTERCLOCKWISE_STORED_ENERGY,
    RING_LINE_OUTPUT_ROW_INPUT_POWER,
    RING_LINE_OUTPUT_ROW_INTRINSIC_LOSS_POWER,
    RING_LINE_OUTPUT_ROW_LEVEL_ONE_BUS_OUTPUT_POWER,
    RING_LINE_OUTPUT_ROW_LEVEL_ONE_CLOCKWISE_DROP_POWER,
    RING_LINE_OUTPUT_ROW_LEVEL_ONE_THROUGH_POWER,
    RING_LINE_OUTPUT_ROW_LEVEL_ZERO_BUS_OUTPUT_POWER,
    RING_LINE_OUTPUT_ROW_LEVEL_ZERO_CLOCKWISE_DROP_POWER,
    RING_LINE_OUTPUT_ROW_LEVEL_ZERO_THROUGH_POWER,
    RING_LINE_OUTPUT_ROW_REFLECTED_POWER,
    RING_LINE_OUTPUT_ROW_THROUGH_POWER,
    RING_OUTPUT_ROW_ABSORBED_POWER_RESONANCE_WAVELENGTH_DERIVATIVE,
    RING_OUTPUT_ROW_LEVEL_ONE_TOTAL_CLOCKWISE_DROP_POWER,
    RING_OUTPUT_ROW_LEVEL_ZERO_TOTAL_CLOCKWISE_DROP_POWER,
    RING_OUTPUT_ROW_TOTAL_ABSORBED_POWER,
    RING_OUTPUT_ROW_TOTAL_CLOCKWISE_DROP_POWER,
    RING_OUTPUT_ROW_TOTAL_INTRINSIC_LOSS_POWER,
    TWO_PI,
    BinaryDataLevels,
    Complex128Matrix,
    Float64Matrix,
    Float64Vector,
    Int64Vector,
    NumericArray,
)
from mrm.plant.optical.response import (
    physics_evaluate_ring_absorbed_power_and_resonance_wavelength_derivative,
)
from mrm.plant.optical.wavelengths import (
    assembly_bus_outputs,
    assembly_ring_field_workspace,
)
from mrm.units import C0

# Python API - the bus


# optical powers and stored energies after following the shared bus.
# use [physical_ring_index, laser_line_index], not bus position.
# p_in, thru, drop, add_out, refl, loss, and absorbed are powers in W - u_cw/u_ccw are energies in J.
# suffixes 0/1 are individual data levels - unsuffixed powers are averaged.
# drop_sum is total monitor input power per ring.
# abs_sum is optical heating power per ring.
# p_out is power per laser line at the bus end.
# pout0/pout1 hold one ring at a fixed data level while other rings are averaged.
# refl_in reports returned reflection power - bound estimates the omitted multiple-reflection effect.
# dabs_dphi is in W/rad and dabs_dlam in W/m when requested - otherwise those slopes are zero.
# loss_sum and drop_sum0/drop_sum1 are per-ring totals.
# x
@dataclass
class BusResult:

    p_in: Float64Matrix
    thru: Float64Matrix
    drop: Float64Matrix
    add_out: Float64Matrix
    refl: Float64Matrix
    loss: Float64Matrix
    absorbed: Float64Matrix
    u_cw: Float64Matrix
    u_ccw: Float64Matrix
    thru1: Float64Matrix
    thru0: Float64Matrix
    drop1: Float64Matrix
    drop0: Float64Matrix
    pout1: Float64Matrix
    pout0: Float64Matrix
    drop_sum: Float64Vector
    abs_sum: Float64Vector
    loss_sum: Float64Vector
    drop_sum1: Float64Vector
    drop_sum0: Float64Vector
    p_out: Float64Vector
    bound: Float64Vector
    refl_in: Float64Vector
    dabs_dphi: Float64Matrix
    dabs_dlam: Float64Vector

# broadcast values to the requested shape, make them contiguous, and reject nonfinite entries.
# x
def _helper_broadcast_finite_array(
    values: ArrayLike,  # values = A (input units) - numerical values to broadcast - type scalar, sequence, or NumPy array
    shape: tuple[int, ...],  # shape = dimensions (1) - target array dimensions - type tuple of integer dimensions
    name: str,  # name = label (1) - diagnostic name used in an error message - type str
    dtype: DTypeLike = np.float64,  # dtype = storage_type (1) - NumPy dtype selector - type NumPy dtype selector
) -> (
    NumericArray  # broadcast_values = A_broadcast (input units) - contiguous finite array with the requested shape - type NumPy array with the requested dtype and shape
):
    broadcast_values = np.ascontiguousarray(np.broadcast_to(np.asarray(values, dtype=dtype), shape))
    # each broadcast value enters the solve and must be finite.
    if not np.all(np.isfinite(broadcast_values)):
        raise ValueError(f"{name} has non-finite entries")
    return broadcast_values

# validate bus inputs and expand scalars/arrays into consistent ring/line shapes.
# return the arrays needed by the kernels, preserving the fixed tuple order.
# per-ring/per-line inputs have shape (N, L) - per-ring values have shape (N,).
# without binary data, level one reuses level zero.
# a bus-order entry is a physical ring index, not a resonance order.
# x
# check the physical ranges and align the bus, ring and laser arrays before light propagates through the bank.
# axes - N = physical rings, L = laser lines.
def _validation_check_and_broadcast_bus_inputs(
    p_in_w: ArrayLike,  # p_in_w = P_in (W) - bus input power per laser line - type scalar, sequence, or NumPy array, shape (L,)
    phi: ArrayLike,  # phi = phi (rad) - round-trip phase before adding coupler phase - type array-like, shape (N, L), converted to float64
    k2_th: ArrayLike,  # k2_th = K_th^2 (1) - through-coupler power fraction - type scalar, sequence, or NumPy array, broadcast to (N, L)
    k2_dr: ArrayLike,  # k2_dr = K_dr^2 (1) - drop-coupler power fraction - type scalar, sequence, or NumPy array, broadcast to (N, L)
    a_rt: ArrayLike,  # a_rt = a (1) - retained round-trip field amplitude - type scalar, sequence, or NumPy array, broadcast to (N, L)
    t_rt_s: ArrayLike,  # t_rt_s = T_rt (s) - round-trip group delay - type scalar, sequence, or NumPy array, broadcast to (N, L)
    eta: ArrayLike,  # eta = eta (1) - absorbed share of intrinsic loss - type scalar, sequence, or NumPy array, broadcast to (N, L)
    bus_order: ArrayLike | None,  # bus_order = b_j (1) - physical ring index at bus position j - type integer array-like, shape (N,), or None
    bus_t2: ArrayLike | None,  # bus_t2 = B_k (1) - power transmission of the bus segment before each ring - type scalar, sequence, NumPy array, or None, broadcast to (N,)
    bus_t2_out: float,  # bus_t2_out = B_out (1) - power transmission of the final bus segment - type float scalar
    psi: ArrayLike | None,  # psi = psi (rad) - additional coupler phase - type scalar, sequence, NumPy array, or None, broadcast to (N, L)
    rb: ArrayLike | None,  # rb = r_b (1) - complex round-trip backscatter coupling by resonance order - type scalar, sequence, NumPy array, or None, shape (orders,) or (N, orders)
    nrz: BinaryDataLevels | None,  # nrz = data_levels (mixed units) - optional p1 (1), phi1 (rad), a1 (1), and eta1 (1) fields - type BinaryDataLevels dict or None
) -> tuple[
    Float64Vector,  # return[0] = P_in (W) - input power per laser line - type float64 ndarray, shape (L,)
    Int64Vector,  # return[1] = bus_order (1) - physical ring indices in traversal order - type int64 ndarray, shape (N,)
    Float64Vector,  # return[2] = B_k (1) - preceding bus segment power transmissions - type float64 ndarray, shape (N,)
    float,  # return[3] = B_out (1) - final bus segment power transmission - type float scalar
    Float64Vector,  # return[4] = p_1 (1) - ones density per ring - type float64 ndarray, shape (N,)
    Float64Matrix,  # return[5] = phi_0 (rad) - level-zero round-trip phases - type float64 ndarray, shape (N, L)
    Float64Matrix,  # return[6] = phi_1 (rad) - level-one round-trip phases - type float64 ndarray, shape (N, L)
    Float64Matrix,  # return[7] = a_0 (1) - level-zero round-trip field transmissions - type float64 ndarray, shape (N, L)
    Float64Matrix,  # return[8] = a_1 (1) - level-one round-trip field transmissions - type float64 ndarray, shape (N, L)
    Float64Matrix,  # return[9] = eta_0 (1) - level-zero absorbed shares of intrinsic loss - type float64 ndarray, shape (N, L)
    Float64Matrix,  # return[10] = eta_1 (1) - level-one absorbed shares of intrinsic loss - type float64 ndarray, shape (N, L)
    Float64Matrix,  # return[11] = psi (rad) - coupler phase - type float64 ndarray, shape (N, L)
    Float64Matrix,  # return[12] = K_th^2 (1) - through-coupler power coupling - type float64 ndarray, shape (N, L)
    Float64Matrix,  # return[13] = K_dr^2 (1) - drop-coupler power coupling - type float64 ndarray, shape (N, L)
    Float64Matrix,  # return[14] = T_rt (s) - round-trip group delay - type float64 ndarray, shape (N, L)
    Complex128Matrix,  # return[15] = r_b (1) - backscatter by ring and resonance order - type complex128 ndarray, shape (N, backscatter_order_count)
    bool,  # return[16] = nrz_enabled (1) - true when two data levels are supplied - type bool scalar
]:
    p_in_w = np.ascontiguousarray(np.atleast_1d(np.asarray(p_in_w, dtype=np.float64)))
    phi = np.asarray(phi, dtype=np.float64)
    # each phase row must specify one round-trip phase per incident laser line.
    if phi.ndim != 2 or phi.shape[1] != p_in_w.shape[0]:
        raise ValueError("phi must be (N, L) with L = len(p_in_w)")
    ring_count, line_count = phi.shape
    ring_line_shape = (ring_count, line_count)
    level0_phase = _helper_broadcast_finite_array(phi, ring_line_shape, "phi")
    # align the two bus couplers with the ring-by-line phase grid.
    through_power_coupling = _helper_broadcast_finite_array(k2_th, ring_line_shape, "k2_th")
    drop_power_coupling = _helper_broadcast_finite_array(k2_dr, ring_line_shape, "k2_dr")
    level0_round_trip_field_transmission = _helper_broadcast_finite_array(a_rt, ring_line_shape, "a_rt")
    round_trip_delay_s = _helper_broadcast_finite_array(t_rt_s, ring_line_shape, "t_rt_s")
    level0_absorbed_share_of_loss = _helper_broadcast_finite_array(eta, ring_line_shape, "eta")
    # an unspecified extra coupler phase gives zero additional phase at every wavelength.
    coupler_phase = _helper_broadcast_finite_array(0.0 if psi is None else psi, ring_line_shape, "psi")
    # the transfer equations require passive couplers with nonzero self-coupling.
    if np.any((through_power_coupling < 0) | (through_power_coupling >= 1)) or np.any(
        (drop_power_coupling < 0) | (drop_power_coupling >= 1)
    ):
        raise ValueError("K^2 must lie in [0, 1)")
    # the ring needs positive transit time and passive round-trip field retention.
    if np.any(
        (level0_round_trip_field_transmission <= 0) | (level0_round_trip_field_transmission > 1)
    ) or np.any(round_trip_delay_s <= 0):
        raise ValueError("a_rt must lie in (0, 1] and t_rt_s > 0")
    # absorbed heat is a fraction of total intrinsic optical loss.
    if np.any((level0_absorbed_share_of_loss < 0) | (level0_absorbed_share_of_loss > 1)):
        raise ValueError("eta must lie in [0, 1]")
    # each line must supply a finite nonnegative optical power.
    if not np.all(np.isfinite(p_in_w)) or np.any(p_in_w < 0):
        raise ValueError("p_in_w must be finite and >= 0")
    # use physical index order by default or follow the supplied bus traversal order.
    ordered_ring_indices = (
        np.arange(ring_count, dtype=np.int64)
        if bus_order is None
        else np.ascontiguousarray(bus_order, dtype=np.int64)
    )
    # propagation must visit each physical ring exactly once.
    if ordered_ring_indices.shape != (ring_count,) or not np.array_equal(
        np.sort(ordered_ring_indices), np.arange(ring_count)
    ):
        raise ValueError("bus_order must be a permutation of range(N)")
    # each bus segment attenuates the incident power before the next coupling event.
    bus_segment_power_transmission = _helper_broadcast_finite_array(
        1.0 if bus_t2 is None else bus_t2, (ring_count,), "bus_t2"
    )
    # passive bus sections transmit a fraction between zero and one.
    if (
        np.any((bus_segment_power_transmission < 0) | (bus_segment_power_transmission > 1))
        or not 0.0 <= float(bus_t2_out) <= 1.0
    ):
        raise ValueError("bus_t2 and bus_t2_out must lie in [0, 1]")
    # zero backscatter is the default for an unspecified scatterer table.
    if rb is None:
        backscatter_by_ring = np.zeros((ring_count, 1), np.complex128)
    else:
        # use the supplied complex scatterer amplitudes to preserve reflection phase.
        backscatter_by_ring = np.asarray(rb, dtype=np.complex128)
        # a single order table can describe every ring.
        if backscatter_by_ring.ndim == 1:
            backscatter_by_ring = np.broadcast_to(
                backscatter_by_ring, (ring_count, backscatter_by_ring.shape[0])
            )
        backscatter_by_ring = np.ascontiguousarray(backscatter_by_ring)
        # interpolation requires at least one order for every ring.
        if backscatter_by_ring.shape[0] != ring_count or backscatter_by_ring.shape[1] < 1:
            raise ValueError("rb must be (M_b,) or (N, M_b)")
        # each half-strength scatterer must transmit some field.
        if np.any(np.abs(backscatter_by_ring) >= 2.0):
            raise ValueError("|r_b| must be < 2")
    # without binary data, a single static response determines the bus output.
    if nrz is None:
        use_two_data_levels = False
        one_probability = np.zeros(ring_count)
        level1_phase, level1_round_trip_field_transmission, level1_absorbed_share_of_loss = (
            level0_phase,
            level0_round_trip_field_transmission,
            level0_absorbed_share_of_loss,
        )
    else:
        # resolve both optical data levels when the caller supplies NRZ parameters.
        use_two_data_levels = True
        one_probability = _helper_broadcast_finite_array(nrz["p1"], (ring_count,), "p1")
        level1_phase = _helper_broadcast_finite_array(nrz.get("phi1", level0_phase), ring_line_shape, "phi1")
        level1_round_trip_field_transmission = _helper_broadcast_finite_array(
            nrz.get("a1", level0_round_trip_field_transmission), ring_line_shape, "a1"
        )
        level1_absorbed_share_of_loss = _helper_broadcast_finite_array(
            nrz.get("eta1", level0_absorbed_share_of_loss), ring_line_shape, "eta1"
        )
        # the binary average needs a valid occurrence probability for data level one.
        if np.any((one_probability < 0) | (one_probability > 1)):
            raise ValueError("p1 must lie in [0, 1]")
        # the second data level must obey the same passive loss and absorption limits.
        if np.any(
            (level1_round_trip_field_transmission <= 0) | (level1_round_trip_field_transmission > 1)
        ) or np.any((level1_absorbed_share_of_loss < 0) | (level1_absorbed_share_of_loss > 1)):
            raise ValueError("nrz a1 must lie in (0, 1] and eta1 in [0, 1]")
    return (
        p_in_w,
        ordered_ring_indices,
        bus_segment_power_transmission,
        float(bus_t2_out),
        one_probability,
        level0_phase,
        level1_phase,
        level0_round_trip_field_transmission,
        level1_round_trip_field_transmission,
        level0_absorbed_share_of_loss,
        level1_absorbed_share_of_loss,
        coupler_phase,
        through_power_coupling,
        drop_power_coupling,
        round_trip_delay_s,
        backscatter_by_ring,
        use_two_data_levels,
    )

# follow each laser line through N rings and return BusResult.
# p_in_w is input power per laser line (L,), in W.
# phi is phase at level zero (N,L), in rad.
# couplings k2_th/k2_dr, amplitude a_rt, delay t_rt_s, and absorbed-loss fraction eta broadcast to (N,L).
# bus_order gives physical ring indices in encounter order.
# bus_t2 is segment POWER transmission before each ring - bus_t2_out is transmission after the last ring.
# psi adds coupler phase.
# rb holds per-order backscatter.
# nrz supplies p1 and level-one phi1/a1/eta1 - None uses one fixed data level.
# method must be exact - m_orders is retained for call compatibility.
# supply lam_m, in m, to request absorbed-power derivatives as well.
# multiply upstream through power by the intervening bus transmission.
# average independent binary data before passing power on.
# different laser lines contribute powers independently.
# reflected light is reported but not re-injected for repeated passes between rings.
# for steady input, eps sums |reflection_i|*|reflection_j| over ring pairs.
# each reflection is a dimensionless field coefficient.
# the forward-power relative error bound is 1/(1-eps)**2-1 for eps<1 - it is infinite otherwise.
# with binary data it uses RMS reflection amplitudes to bound the averaged error to leading order, not the worst data pattern.
# it can grow when several rings approach the same laser line.
# see the compact-model notes and tests/verification/test_optics.py.
# x
# send the laser spectrum down the bus in physical order, using each ring's transmitted light as the next ring's input.
# axes - N = physical rings, L = laser lines.
def physics_propagate_bus_spectrum(
    p_in_w: ArrayLike,  # p_in_w = P_in (W) - bus input power per laser line - type scalar, sequence, or NumPy array, shape (L,)
    phi: ArrayLike,  # phi = phi (rad) - round-trip phase before adding coupler phase - type array-like, shape (N, L), converted to float64
    k2_th: ArrayLike,  # k2_th = K_th^2 (1) - through-coupler power fraction - type scalar, sequence, or NumPy array, broadcast to (N, L)
    k2_dr: ArrayLike,  # k2_dr = K_dr^2 (1) - drop-coupler power fraction - type scalar, sequence, or NumPy array, broadcast to (N, L)
    a_rt: ArrayLike,  # a_rt = a (1) - retained round-trip field amplitude - type scalar, sequence, or NumPy array, broadcast to (N, L)
    t_rt_s: ArrayLike,  # t_rt_s = T_rt (s) - round-trip group delay - type scalar, sequence, or NumPy array, broadcast to (N, L)
    eta: ArrayLike,  # eta = eta (1) - absorbed share of intrinsic loss - type scalar, sequence, or NumPy array, broadcast to (N, L)
    bus_order: ArrayLike | None = None,  # bus_order = b_j (1) - physical ring index at bus position j - type integer array-like, shape (N,), or None
    bus_t2: ArrayLike | None = None,  # bus_t2 = B_k (1) - power transmission of the bus segment before each ring - type scalar, sequence, NumPy array, or None, broadcast to (N,)
    bus_t2_out: float = 1.0,  # bus_t2_out = B_out (1) - power transmission of the final bus segment - type float scalar
    psi: ArrayLike | None = None,  # psi = psi (rad) - additional coupler phase - type scalar, sequence, NumPy array, or None, broadcast to (N, L)
    rb: ArrayLike | None = None,  # rb = r_b (1) - complex round-trip backscatter coupling by resonance order - type scalar, sequence, NumPy array, or None, shape (orders,) or (N, orders)
    nrz: BinaryDataLevels | None = None,  # nrz = data_levels (mixed units) - optional p1 (1), phi1 (rad), a1 (1), and eta1 (1) fields - type BinaryDataLevels dict or None
    method: str = "exact",  # method = model (1) - must be exact - type str
    m_orders: int = 3,  # m_orders = reserved count (1) - retained for existing call layouts - type int scalar
    lam_m: ArrayLike | None = None,  # lam_m = lambda_L (m) - laser wavelength - type scalar, sequence, NumPy array, or None
) -> (
    BusResult  # return = BusResult (mixed units) - powers (W), energies (J), slopes (W/rad and W/m), and bound (1) - type BusResult record
):
    prepared_inputs = _validation_check_and_broadcast_bus_inputs(
        p_in_w, phi, k2_th, k2_dr, a_rt, t_rt_s, eta, bus_order, bus_t2, bus_t2_out, psi, rb, nrz
    )
    (
        bus_input_power_w,
        ordered_ring_indices,
        bus_segment_power_transmission,
        output_segment_power_transmission,
        one_probability,
        level0_phase,
        level1_phase,
        level0_round_trip_field_transmission,
        level1_round_trip_field_transmission,
        level0_absorbed_share_of_loss,
        level1_absorbed_share_of_loss,
        coupler_phase,
        through_power_coupling,
        drop_power_coupling,
        round_trip_delay_s,
        backscatter_by_ring,
        use_two_data_levels,
    ) = prepared_inputs
    ring_count, line_count = level0_phase.shape
    # bus propagation uses the exact ring transfer solution.
    if method != "exact":
        raise ValueError("only exact ring optics is supported - TCMT is archived")
    # each ring needs at least one entry in its backscatter order table.
    if int(m_orders) < 1:
        raise ValueError("m_orders must be >= 1")
    with_slope = lam_m is not None
    # a wavelength slope needs wavelength and phase sensitivity for the chain rule.
    if with_slope:
        line_wavelength_m = _helper_broadcast_finite_array(lam_m, (ring_count, line_count), "lam_m")
        # convert a rigid resonance shift into a phase shift for each incident wavelength.
        d_phase_d_resonance_wavelength = np.ascontiguousarray(
            TWO_PI * C0 * round_trip_delay_s / (line_wavelength_m * line_wavelength_m)
        )
    else:
        # a power-only request needs no phase-to-wavelength conversion.
        d_phase_d_resonance_wavelength = np.zeros((ring_count, line_count))
    ring_line_outputs, ring_outputs, line_outputs = assembly_bus_outputs(ring_count, line_count)
    complex_workspace, real_workspace, current_ring_power_w = assembly_ring_field_workspace(line_count)
    physics_propagate_bus_optical_power_into_output_buffers(
        bus_input_power_w,
        ordered_ring_indices,
        bus_segment_power_transmission,
        output_segment_power_transmission,
        one_probability,
        level0_phase,
        level1_phase,
        level0_round_trip_field_transmission,
        level1_round_trip_field_transmission,
        level0_absorbed_share_of_loss,
        level1_absorbed_share_of_loss,
        coupler_phase,
        through_power_coupling,
        drop_power_coupling,
        round_trip_delay_s,
        backscatter_by_ring,
        d_phase_d_resonance_wavelength,
        use_two_data_levels,
        False,
        int(m_orders),
        with_slope,
        ring_line_outputs,
        ring_outputs,
        line_outputs,
        current_ring_power_w,
        complex_workspace,
        real_workspace,
    )
    return BusResult(
        p_in=ring_line_outputs[RING_LINE_OUTPUT_ROW_INPUT_POWER],
        thru=ring_line_outputs[RING_LINE_OUTPUT_ROW_THROUGH_POWER],
        drop=ring_line_outputs[RING_LINE_OUTPUT_ROW_CLOCKWISE_DROP_POWER],
        add_out=ring_line_outputs[RING_LINE_OUTPUT_ROW_COUNTERCLOCKWISE_ADD_PORT_POWER],
        refl=ring_line_outputs[RING_LINE_OUTPUT_ROW_REFLECTED_POWER],
        loss=ring_line_outputs[RING_LINE_OUTPUT_ROW_INTRINSIC_LOSS_POWER],
        absorbed=ring_line_outputs[RING_LINE_OUTPUT_ROW_ABSORBED_POWER],
        u_cw=ring_line_outputs[RING_LINE_OUTPUT_ROW_CLOCKWISE_STORED_ENERGY],
        u_ccw=ring_line_outputs[RING_LINE_OUTPUT_ROW_COUNTERCLOCKWISE_STORED_ENERGY],
        thru1=ring_line_outputs[RING_LINE_OUTPUT_ROW_LEVEL_ONE_THROUGH_POWER],
        thru0=ring_line_outputs[RING_LINE_OUTPUT_ROW_LEVEL_ZERO_THROUGH_POWER],
        drop1=ring_line_outputs[RING_LINE_OUTPUT_ROW_LEVEL_ONE_CLOCKWISE_DROP_POWER],
        drop0=ring_line_outputs[RING_LINE_OUTPUT_ROW_LEVEL_ZERO_CLOCKWISE_DROP_POWER],
        pout1=ring_line_outputs[RING_LINE_OUTPUT_ROW_LEVEL_ONE_BUS_OUTPUT_POWER],
        pout0=ring_line_outputs[RING_LINE_OUTPUT_ROW_LEVEL_ZERO_BUS_OUTPUT_POWER],
        drop_sum=ring_outputs[RING_OUTPUT_ROW_TOTAL_CLOCKWISE_DROP_POWER],
        abs_sum=ring_outputs[RING_OUTPUT_ROW_TOTAL_ABSORBED_POWER],
        loss_sum=ring_outputs[RING_OUTPUT_ROW_TOTAL_INTRINSIC_LOSS_POWER],
        drop_sum1=ring_outputs[RING_OUTPUT_ROW_LEVEL_ONE_TOTAL_CLOCKWISE_DROP_POWER],
        drop_sum0=ring_outputs[RING_OUTPUT_ROW_LEVEL_ZERO_TOTAL_CLOCKWISE_DROP_POWER],
        p_out=line_outputs[LASER_LINE_OUTPUT_ROW_BUS_OUTPUT_POWER],
        bound=line_outputs[LASER_LINE_OUTPUT_ROW_FORWARD_POWER_RELATIVE_ERROR_BOUND],
        refl_in=line_outputs[LASER_LINE_OUTPUT_ROW_BUS_INPUT_RETURNED_REFLECTION_POWER],
        dabs_dphi=ring_line_outputs[RING_LINE_OUTPUT_ROW_ABSORBED_POWER_ROUND_TRIP_PHASE_DERIVATIVE],
        dabs_dlam=ring_outputs[RING_OUTPUT_ROW_ABSORBED_POWER_RESONANCE_WAVELENGTH_DERIVATIVE],
    )

# return each ring's absorbed power (W) and resonance-wavelength derivative (W/m).
# p_in_ring_w has shape (N,L) and fixes the input power already delivered to each ring.
# lam_m is the laser wavelength in m.
# other inputs follow physics_propagate_bus_spectrum().
# shift each ring's resonance comb rigidly - hold input power, coupling, attenuation, and absorption fraction fixed.
# this analytic derivative is used by the implicit thermal solver.
# (todo) why are there so many wrappers??
# x
# calculate each ring's heat and its local wavelength slope with that ring's incident spectrum held fixed.
# axes - N = physical rings, L = laser lines.
def physics_absorbed_power_and_resonance_slope(
    p_in_ring_w: ArrayLike,  # p_in_ring_w = P_in,k,l (W) - input power at each ring and laser line - type array-like, shape (N, L), converted to float64
    phi: ArrayLike,  # phi = phi (rad) - round-trip phase before adding coupler phase - type array-like, shape (N, L), converted to float64
    k2_th: ArrayLike,  # k2_th = K_th^2 (1) - through-coupler power fraction - type scalar, sequence, or NumPy array, broadcast to (N, L)
    k2_dr: ArrayLike,  # k2_dr = K_dr^2 (1) - drop-coupler power fraction - type scalar, sequence, or NumPy array, broadcast to (N, L)
    a_rt: ArrayLike,  # a_rt = a (1) - retained round-trip field amplitude - type scalar, sequence, or NumPy array, broadcast to (N, L)
    t_rt_s: ArrayLike,  # t_rt_s = T_rt (s) - round-trip group delay - type scalar, sequence, or NumPy array, broadcast to (N, L)
    eta: ArrayLike,  # eta = eta (1) - absorbed share of intrinsic loss - type scalar, sequence, or NumPy array, broadcast to (N, L)
    lam_m: ArrayLike,  # lam_m = lambda_L (m) - laser wavelength - type scalar, sequence, or NumPy array
    psi: ArrayLike | None = None,  # psi = psi (rad) - additional coupler phase - type scalar, sequence, NumPy array, or None, broadcast to (N, L)
    rb: ArrayLike | None = None,  # rb = r_b (1) - complex round-trip backscatter coupling by resonance order - type scalar, sequence, NumPy array, or None, shape (orders,) or (N, orders)
    nrz: BinaryDataLevels | None = None,  # nrz = data_levels (mixed units) - optional p1 (1), phi1 (rad), a1 (1), and eta1 (1) fields - type BinaryDataLevels dict or None
    method: str = "exact",  # method = model (1) - must be exact - type str
    m_orders: int = 3,  # m_orders = reserved count (1) - retained for existing call layouts - type int scalar
) -> tuple[
    Float64Vector,  # absorbed_power_w = P_abs (W) - absorbed power per ring - type float64 ndarray, shape (N,)
    Float64Vector,  # d_absorbed_power_d_resonance_wavelength = dP_abs/dlambda_r (W/m) - rigid resonance-shift derivative - type float64 ndarray, shape (N,)
]:
    # the thermal derivative is evaluated with the exact ring solution.
    if method != "exact":
        raise ValueError("only exact ring optics is supported - TCMT is archived")
    p_in_ring_w = np.ascontiguousarray(np.asarray(p_in_ring_w, dtype=np.float64))
    # the incident spectrum has separate physical-ring and laser-line axes.
    if p_in_ring_w.ndim != 2:
        raise ValueError("p_in_ring_w must be (N, L)")
    prepared_inputs = _validation_check_and_broadcast_bus_inputs(
        p_in_ring_w[0], phi, k2_th, k2_dr, a_rt, t_rt_s, eta, None, None, 1.0, psi, rb, nrz
    )
    (
        _,
        _,
        _,
        _,
        one_probability,
        level0_phase,
        level1_phase,
        level0_round_trip_field_transmission,
        level1_round_trip_field_transmission,
        level0_absorbed_share_of_loss,
        level1_absorbed_share_of_loss,
        coupler_phase,
        through_power_coupling,
        drop_power_coupling,
        round_trip_delay_s,
        backscatter_by_ring,
        use_two_data_levels,
    ) = prepared_inputs
    ring_count, line_count = level0_phase.shape
    # align wavelength and phase before converting the loss slope to watts per metre.
    line_wavelength_m = _helper_broadcast_finite_array(lam_m, (ring_count, line_count), "lam_m")
    # the phase slope per metre of resonance shift is two pi times light speed times group delay divided by wavelength squared.
    d_phase_d_resonance_wavelength = np.ascontiguousarray(
        TWO_PI * C0 * round_trip_delay_s / (line_wavelength_m * line_wavelength_m)
    )
    # each ring needs the incident power for every wavelength in its phase row.
    if p_in_ring_w.shape != (ring_count, line_count):
        raise ValueError("p_in_ring_w must be (N, L)")
    complex_workspace, real_workspace, _ = assembly_ring_field_workspace(line_count)
    absorbed_power_w = np.empty(ring_count)
    d_absorbed_power_d_resonance_wavelength = np.empty(ring_count)
    # sum the line contributions separately for each heated ring.
    for ring_index in range(ring_count):
        absorbed_power_w[ring_index], d_absorbed_power_d_resonance_wavelength[ring_index] = (
            physics_evaluate_ring_absorbed_power_and_resonance_wavelength_derivative(
                ring_index,
                np.ascontiguousarray(p_in_ring_w[ring_index]),
                one_probability[ring_index],
                level0_phase,
                level1_phase,
                level0_round_trip_field_transmission,
                level1_round_trip_field_transmission,
                level0_absorbed_share_of_loss,
                level1_absorbed_share_of_loss,
                coupler_phase,
                through_power_coupling,
                drop_power_coupling,
                round_trip_delay_s,
                backscatter_by_ring,
                d_phase_d_resonance_wavelength,
                use_two_data_levels,
                False,
                int(m_orders),
                complex_workspace,
                real_workspace,
            )
        )
    return (
        absorbed_power_w,
        d_absorbed_power_d_resonance_wavelength,
    )
