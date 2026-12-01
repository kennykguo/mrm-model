# Evaluate an isolated ring for a set of incident fields and return its four port responses.
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numba import njit
from numpy.typing import ArrayLike

from mrm.plant.optical.fields import (
    solver_exact_ring_fields_and_phase_derivatives,
)
from mrm.plant.optical.layout import (
    Complex128Array,
    Complex128Matrix,
    Complex128Vector,
    Float64Array,
    Float64Matrix,
    Float64Vector,
    RealValue,
)


# Python API - one ring with the general steady-state field solve
# the loop of `_physics_evaluate_ring_response` over flattened inputs.
# out_c stores four outgoing port fields in sqrt(W).
# out_f stores two energies in J, intrinsic loss in W, and three phase derivatives in W/rad.
# x
@njit(cache=True)
def physics_evaluate_ring_response_for_input_samples(
    phi: Float64Vector,  # phi = phi (rad) - total round-trip phase including coupler phase - type float64 ndarray, shape (evaluation_count,)
    k2_th: Float64Vector,  # k2_th = K_th^2 (1) - through-coupler power fraction - type float64 ndarray, shape (evaluation_count,)
    k2_dr: Float64Vector,  # k2_dr = K_dr^2 (1) - drop-coupler power fraction - type float64 ndarray, shape (evaluation_count,)
    a_rt: Float64Vector,  # a_rt = a (1) - retained round-trip field amplitude - type float64 ndarray, shape (evaluation_count,)
    t_rt: Float64Vector,  # t_rt = T_rt (s) - round-trip group delay - type float64 ndarray, shape (evaluation_count,)
    rb: Complex128Vector,  # rb = r_b (1) - complex round-trip backscatter coupling by resonance order - type complex128 ndarray, shape (backscatter_order_count,)
    s0: Complex128Vector,  # s0 = s_in,0 (sqrt(W)) - incoming field at port 0 - type complex128 ndarray, shape (evaluation_count,)
    s1: Complex128Vector,  # s1 = s_in,1 (sqrt(W)) - incoming field at port 1 - type complex128 ndarray, shape (evaluation_count,)
    s2: Complex128Vector,  # s2 = s_in,2 (sqrt(W)) - incoming field at port 2 - type complex128 ndarray, shape (evaluation_count,)
    s3: Complex128Vector,  # s3 = s_in,3 (sqrt(W)) - incoming field at port 3 - type complex128 ndarray, shape (evaluation_count,)
    use_tcmt: bool,  # use_tcmt = reserved flag (1) - must be false to preserve the compiled call layout - type bool scalar
    m_orders: int,  # m_orders = reserved count (1) - retained for existing call layouts - type int scalar
    out_c: Complex128Matrix,  # out_c = S_out (sqrt(W)) - complex outgoing fields at ports zero through three - type complex128 ndarray, shape (4, evaluation_count)
    out_f: Float64Matrix,  # out_f = R_out (mixed units) - rows U_cw/U_ccw (J), P_loss (W), then three power slopes (W/rad) - type float64 ndarray, shape (6, evaluation_count)
) -> (
    None  # return = None - write complex port fields to out_c and the real energy and loss quantities to out_f - type None
):
    # the sampled field solver implements the exact transfer equations.
    if use_tcmt:
        raise ValueError("TCMT is archived - use exact ring optics")
    evaluation_count = phi.shape[0]
    # each sample has its own incident fields and ring coefficients.
    for evaluation_index in range(evaluation_count):
        # solve both circulation directions and their phase derivatives for this sample.
        line_response = solver_exact_ring_fields_and_phase_derivatives(
            phi[evaluation_index],
            -math.log(a_rt[evaluation_index]),
            math.sqrt(1.0 - k2_th[evaluation_index]),
            math.sqrt(k2_th[evaluation_index]),
            math.sqrt(1.0 - k2_dr[evaluation_index]),
            math.sqrt(k2_dr[evaluation_index]),
            t_rt[evaluation_index],
            rb,
            s0[evaluation_index],
            s1[evaluation_index],
            s2[evaluation_index],
            s3[evaluation_index],
        )
        out_c[0, evaluation_index] = line_response[0]
        out_c[1, evaluation_index] = line_response[1]
        out_c[2, evaluation_index] = line_response[2]
        out_c[3, evaluation_index] = line_response[3]
        out_f[0, evaluation_index] = line_response[4]
        # preserve the output ordering expected by the public response record.
        out_f[1, evaluation_index] = line_response[5]
        out_f[2, evaluation_index] = line_response[6]
        out_f[3, evaluation_index] = line_response[7]
        out_f[4, evaluation_index] = line_response[8]
        out_f[5, evaluation_index] = line_response[9]

# hold one ring's settled optical response at the broadcast input shape.
# refl = s_reflected (sqrt(W)) - complex field at port 0
# thru = s_through (sqrt(W)) - complex field at port 1
# drop = s_drop (sqrt(W)) - complex field at the monitor port 2
# add_out = s_add_out (sqrt(W)) - complex field at port 3
# u_cw = U_cw (J) - clockwise stored energy
# u_ccw = U_ccw (J) - counter-clockwise stored energy
# p_loss = P_loss (W) - absorption, scattering, and radiation
# dloss_dphi = dP_loss/dphi (W/rad)
# dthru_dphi = dP_through/dphi (W/rad)
# ddrop_dphi = dP_drop/dphi (W/rad)
# p_refl, p_thru, p_drop, and p_add_out return |s|^2 (W).
# the monitor receives p_drop, and eta*p_loss heats the ring.
@dataclass
class RingResponse:

    refl: Complex128Array
    thru: Complex128Array
    drop: Complex128Array
    add_out: Complex128Array
    u_cw: Float64Array
    u_ccw: Float64Array
    p_loss: Float64Array
    dloss_dphi: Float64Array
    dthru_dphi: Float64Array
    ddrop_dphi: Float64Array

    # return reflected power in W from the squared field magnitude.
    @property
    def physics_reflected_power(
        self: RingResponse,  # self = response (mixed units) - outgoing fields in sqrt(W), circulating energies in J and port response slopes in W/rad - type RingResponse record
    ) -> (
        RealValue  # return = P_reflected (W) - squared magnitude of the corresponding port field - type real scalar or real NumPy array, broadcast sample shape
    ):
        # the reflected port power is the squared magnitude of its outgoing field.
        return np.abs(self.refl) ** 2

    # return through-port power in W from the squared field magnitude.
    @property
    def physics_through_port_power(
        self: RingResponse,  # self = response (mixed units) - outgoing fields in sqrt(W), circulating energies in J and port response slopes in W/rad - type RingResponse record
    ) -> (
        RealValue  # return = P_through (W) - squared magnitude of the corresponding port field - type real scalar or real NumPy array, broadcast sample shape
    ):
        # the through-port power is the squared magnitude of its outgoing field.
        return np.abs(self.thru) ** 2

    # return monitor drop-port power in W from the squared field magnitude.
    @property
    def physics_drop_port_power(
        self: RingResponse,  # self = response (mixed units) - outgoing fields in sqrt(W), circulating energies in J and port response slopes in W/rad - type RingResponse record
    ) -> (
        RealValue  # return = P_drop (W) - squared magnitude of the corresponding port field - type real scalar or real NumPy array, broadcast sample shape
    ):
        # the drop-port power is the squared magnitude of its outgoing field.
        return np.abs(self.drop) ** 2

    # return add-port power in W from the squared field magnitude.
    @property
    def physics_add_port_power(
        self: RingResponse,  # self = response (mixed units) - outgoing fields in sqrt(W), circulating energies in J and port response slopes in W/rad - type RingResponse record
    ) -> (
        RealValue  # return = P_add (W) - squared magnitude of the corresponding port field - type real scalar or real NumPy array, broadcast sample shape
    ):
        # the add-port power is the squared magnitude of its outgoing field.
        return np.abs(self.add_out) ** 2

    # total incoming power [W] for an energy-balance check.
    def physics_total_incident_power(
        self: RingResponse,  # self = response (mixed units) - outgoing fields in sqrt(W), circulating energies in J and port response slopes in W/rad - type RingResponse record
        s_in: ArrayLike,  # s_in = s_in,0 (sqrt(W)) - incoming field at port 0 - type scalar, sequence, or NumPy array, broadcast sample shape
        s_thru_in: ArrayLike = 0.0,  # s_thru_in = s_in,1 (sqrt(W)) - incoming field at port 1 - type scalar, sequence, or NumPy array, broadcast sample shape
        s_drop_in: ArrayLike = 0.0,  # s_drop_in = s_in,2 (sqrt(W)) - incoming field at port 2 - type scalar, sequence, or NumPy array, broadcast sample shape
        s_add: ArrayLike = 0.0,  # s_add = s_in,3 (sqrt(W)) - incoming field at port 3 - type scalar, sequence, or NumPy array, broadcast sample shape
    ) -> (
        RealValue  # return = sum_j|s_in,j|^2 (W) - total incoming power across all four ports - type real scalar or real NumPy array, broadcast sample shape
    ):
        # sum incident powers across ports to get the total optical input.
        return sum(
            np.abs(np.asarray(incoming_amplitude)) ** 2
            for incoming_amplitude in (s_in, s_thru_in, s_drop_in, s_add)
        )

# check per-order backscatter and return a one-dimensional complex array.
# None means no backscatter and becomes one zero.
# require at least one entry and |rb| < 2, so each scatterer's amplitude reflection magnitude |rb|/2 remains below one.
# x
def _validation_backscatter_array(
    rb: ArrayLike | None,  # rb = r_b (1) - complex round-trip backscatter coupling by resonance order - type scalar, sequence, NumPy array, or None, shape (orders,)
) -> (
    Complex128Vector  # return = r_b[n] (1) - one-dimensional complex coupling table - type complex128 ndarray, shape (backscatter_order_count,)
):
    # an unspecified scatterer gives zero coupling between circulation directions.
    if rb is None:
        return np.zeros(1, dtype=np.complex128)
    rb = np.atleast_1d(np.asarray(rb, dtype=np.complex128))
    # interpolation needs a sequence containing at least one longitudinal order.
    if rb.ndim != 1 or rb.size == 0:
        raise ValueError("rb must be a 1-D array of per-order round-trip backscatter values")
    # each scatterer receives half the round-trip amplitude and needs positive transmission.
    if np.any(np.abs(rb) >= 2.0):
        raise ValueError("|r_b| must be < 2 (each scatterer of the pair has |rho| = |r_b|/2 < 1)")
    return rb

# broadcast inputs to a shared shape, validate them, solve, and return RingResponse.
# x
def _physics_evaluate_ring_response(
    phi_rad: ArrayLike,  # phi_rad = phi (rad) - round-trip phase before adding coupler phase - type scalar, sequence, or NumPy array, broadcast sample shape
    k2_th: ArrayLike,  # k2_th = K_th^2 (1) - through-coupler power fraction - type scalar, sequence, or NumPy array, broadcast sample shape
    k2_dr: ArrayLike,  # k2_dr = K_dr^2 (1) - drop-coupler power fraction - type scalar, sequence, or NumPy array, broadcast sample shape
    a_rt: ArrayLike,  # a_rt = a (1) - retained round-trip field amplitude - type scalar, sequence, or NumPy array, broadcast sample shape
    t_rt_s: ArrayLike,  # t_rt_s = T_rt (s) - round-trip group delay - type scalar, sequence, or NumPy array, broadcast sample shape
    rb: ArrayLike | None,  # rb = r_b (1) - complex round-trip backscatter coupling by resonance order - type scalar, sequence, NumPy array, or None, shape (orders,)
    psi_rad: ArrayLike,  # psi_rad = psi (rad) - additional coupler phase - type scalar, sequence, or NumPy array, broadcast sample shape
    s_in: ArrayLike,  # s_in = s_in,0 (sqrt(W)) - incoming field at port 0 - type scalar, sequence, or NumPy array, broadcast sample shape
    s_thru_in: ArrayLike,  # s_thru_in = s_in,1 (sqrt(W)) - incoming field at port 1 - type scalar, sequence, or NumPy array, broadcast sample shape
    s_drop_in: ArrayLike,  # s_drop_in = s_in,2 (sqrt(W)) - incoming field at port 2 - type scalar, sequence, or NumPy array, broadcast sample shape
    s_add: ArrayLike,  # s_add = s_in,3 (sqrt(W)) - incoming field at port 3 - type scalar, sequence, or NumPy array, broadcast sample shape
    use_tcmt: bool,  # use_tcmt = reserved flag (1) - must be false to preserve the compiled call layout - type bool scalar
    m_orders: int,  # m_orders = reserved count (1) - retained for existing call layouts - type int scalar
) -> (
    RingResponse  # return = RingResponse (mixed units) - fields (sqrt(W)), energies (J), loss (W), and power slopes (W/rad) - type RingResponse record
):
    broadcast_inputs = np.broadcast_arrays(
        np.asarray(phi_rad, float),
        np.asarray(k2_th, float),
        np.asarray(k2_dr, float),
        np.asarray(a_rt, float),
        np.asarray(t_rt_s, float),
        np.asarray(psi_rad, float),
        np.asarray(s_in, complex),
        np.asarray(s_thru_in, complex),
        np.asarray(s_drop_in, complex),
        np.asarray(s_add, complex),
    )
    output_shape = broadcast_inputs[0].shape
    (
        round_trip_phase,
        through_power_coupling,
        drop_power_coupling,
        round_trip_field_transmission,
        round_trip_delay_s,
        coupler_phase,
        input_field,
        backward_through_field,
        backward_drop_field,
        add_field,
    ) = (np.ascontiguousarray(input_array).ravel() for input_array in broadcast_inputs)
    # nonfinite fields or coefficients would contaminate the full ring response.
    if not all(
        np.all(np.isfinite(input_array))
        for input_array in (
            round_trip_phase,
            through_power_coupling,
            drop_power_coupling,
            round_trip_field_transmission,
            round_trip_delay_s,
            coupler_phase,
            input_field,
            backward_through_field,
            backward_drop_field,
            add_field,
        )
    ):
        raise ValueError("inputs must be finite")
    # power coupling must leave a nonzero field self-coupling in each bus.
    if np.any((through_power_coupling < 0) | (through_power_coupling >= 1)) or np.any(
        (drop_power_coupling < 0) | (drop_power_coupling >= 1)
    ):
        raise ValueError("K^2 must lie in [0, 1)")
    # a passive ring retains a positive fraction of its field after a round trip.
    if np.any((round_trip_field_transmission <= 0) | (round_trip_field_transmission > 1)):
        raise ValueError("a_rt must lie in (0, 1]")
    # energy integrates over a positive transit time.
    if np.any(round_trip_delay_s <= 0):
        raise ValueError("t_rt_s must be > 0")
    outgoing_fields = np.empty((4, round_trip_phase.size), np.complex128)
    power_energy_and_slopes = np.empty((6, round_trip_phase.size), np.float64)
    # evaluate independent broadcast samples in flat buffers before restoring their original axes.
    physics_evaluate_ring_response_for_input_samples(
        round_trip_phase + coupler_phase,
        through_power_coupling,
        drop_power_coupling,
        round_trip_field_transmission,
        round_trip_delay_s,
        _validation_backscatter_array(rb),
        input_field,
        backward_through_field,
        backward_drop_field,
        add_field,
        bool(use_tcmt),
        int(m_orders),
        outgoing_fields,
        power_energy_and_slopes,
    )
    field_outputs = [input_array.reshape(output_shape) for input_array in outgoing_fields]
    scalar_outputs = [input_array.reshape(output_shape) for input_array in power_energy_and_slopes]
    # restore the broadcast sample shape for each field and power in the response.
    return RingResponse(
        field_outputs[0],
        field_outputs[1],
        field_outputs[2],
        field_outputs[3],
        scalar_outputs[0],
        scalar_outputs[1],
        scalar_outputs[2],
        scalar_outputs[3],
        scalar_outputs[4],
        scalar_outputs[5],
    )

# solve the settled, two-direction response of one add-drop ring.
# inputs follow NumPy broadcasting, and k2_dr=0 gives an all-pass ring.
# solve a 2x2 complex system with no resonance-order truncation.
# the drop coupler is halfway around the ring.
# reciprocal scatterers at one-quarter and three-quarters of a trip preserve energy.
# outgoing power plus intrinsic loss equals total incoming power to rounding.
# the scattering matrix is reciprocal and is unitary when a_rt=1.
# the scatterer pair gives near-resonance TCMT differences of order 1/finesse^2.
# use absolute phase to keep the correct rb entry for each resonance order.
# cos^2/sin^2 interpolation is flat at each resonance and preserves energy.
# re-anchoring by 2*pi*len(rb) preserves the order assignment.
# see docs/research/03_mrm_compact_models.md for the equivalent-scatterer assumptions.
# (todo) - what's the point of this function if we can just wrap the other function in here?
def physics_evaluate_exact_ring_response(
    phi_rad: ArrayLike,  # phi_rad = phi (rad) - absolute round-trip phase - type scalar, sequence, or NumPy array, broadcast sample shape
    k2_th: ArrayLike,  # k2_th = K_th^2 (1) - through-coupler power fraction - type scalar, sequence, or NumPy array, broadcast sample shape
    k2_dr: ArrayLike,  # k2_dr = K_dr^2 (1) - drop-coupler power fraction - type scalar, sequence, or NumPy array, broadcast sample shape
    a_rt: ArrayLike,  # a_rt = a (1) - retained round-trip field amplitude - type scalar, sequence, or NumPy array, broadcast sample shape
    t_rt_s: ArrayLike,  # t_rt_s = T_rt (s) - round-trip group delay - type scalar, sequence, or NumPy array, broadcast sample shape
    rb: ArrayLike | None = None,  # rb = r_b (1) - optional complex backscatter by resonance order - type scalar, sequence, NumPy array, or None, shape (orders,)
    psi_rad: ArrayLike = 0.0,  # psi_rad = psi (rad) - additional coupler phase - type scalar, sequence, or NumPy array, broadcast sample shape
    s_in: ArrayLike = 1.0,  # s_in = s_0 (sqrt(W)) - incoming field at port 0 - type scalar, sequence, or NumPy array, broadcast sample shape
    s_thru_in: ArrayLike = 0.0,  # s_thru_in = s_1 (sqrt(W)) - incoming field at port 1 - type scalar, sequence, or NumPy array, broadcast sample shape
    s_drop_in: ArrayLike = 0.0,  # s_drop_in = s_2 (sqrt(W)) - incoming field at port 2 - type scalar, sequence, or NumPy array, broadcast sample shape
    s_add: ArrayLike = 0.0,  # s_add = s_3 (sqrt(W)) - incoming field at port 3 - type scalar, sequence, or NumPy array, broadcast sample shape
) -> (
    RingResponse  # return = RingResponse (mixed units) - outgoing fields in sqrt(W), stored energies in J, intrinsic loss in W and power slopes in W/rad - type RingResponse record
):
    # broadcast the incident port fields and solve the steady circulating fields at each requested phase.
    return _physics_evaluate_ring_response(
        phi_rad, k2_th, k2_dr, a_rt, t_rt_s, rb, psi_rad, s_in, s_thru_in, s_drop_in, s_add, False, 1
    )

# return S[output_port, input_port], the 4×4 complex field scattering matrix.
# excite one port at a time with unit amplitude.
# ports follow the module's 0–3 order.
# the exact matrix is reciprocal, S=S.T, and passive, S.H*S<=I - it is unitary when a_rt=1.
# x
def physics_ring_scattering_matrix(
    phi_rad: float,  # phi_rad = phi (rad) - round-trip phase before adding coupler phase - type float scalar
    k2_th: float,  # k2_th = K_th^2 (1) - through-coupler power fraction - type float scalar
    k2_dr: float,  # k2_dr = K_dr^2 (1) - drop-coupler power fraction - type float scalar
    a_rt: float,  # a_rt = a (1) - retained round-trip field amplitude - type float scalar
    t_rt_s: float,  # t_rt_s = T_rt (s) - round-trip group delay - type float scalar
    rb: ArrayLike | None = None,  # rb = r_b (1) - complex round-trip backscatter coupling by resonance order - type scalar, sequence, NumPy array, or None, shape (orders,)
    psi_rad: float = 0.0,  # psi_rad = psi (rad) - additional coupler phase - type float scalar
    method: str = "exact",  # method = model (1) - must be exact - type str
    m_orders: int = 3,  # m_orders = reserved count (1) - retained for existing call layouts - type int scalar
) -> (
    Complex128Matrix  # scattering_matrix = S (1) - output field divided by input field at each port pair - type complex128 ndarray, shape (4, 4)
):
    # the scattering matrix uses the exact four-port ring solution.
    if method != "exact":
        raise ValueError("only exact ring optics is supported - TCMT is archived")
    scattering_matrix = np.empty((4, 4), np.complex128)
    # excite one port at a time to obtain consecutive columns of the scattering matrix.
    for input_port, input_argument in enumerate(("s_in", "s_thru_in", "s_drop_in", "s_add")):
        response = physics_evaluate_exact_ring_response(
            float(phi_rad),
            float(k2_th),
            float(k2_dr),
            float(a_rt),
            float(t_rt_s),
            rb=rb,
            psi_rad=float(psi_rad),
            **{"s_in": 0.0, input_argument: 1.0},
        )
        scattering_matrix[:, input_port] = [
            complex(response.refl),
            complex(response.thru),
            complex(response.drop),
            complex(response.add_out),
        ]
    return scattering_matrix
