# Run the observer and regulator on flat arrays at a controller edge.
from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numba as nb
import numpy as np

from mrm.control.api import (
    SPEC_F_HEADER,
    SPEC_I_M,
    SPEC_I_N_RINGS,
    CompiledController,
    ControllerSpec,
    helper_actuator_channel_offset,
    helper_float_controller_parameter,
    helper_integer_controller_parameter,
    helper_sensor_channel_offset,
)
from mrm.control.baselines.lqg.design import (
    ST_INIT,
    ST_LOCK,
    LqgDesign,
)
from mrm.control.baselines.lqg.observer import (
    KalmanLQG,
)
from mrm.core.channels import ActId, ObsId

# p_f64 starts with a header, then one _packing_ring_block(nz) block per ring.
# each block has nz^2+7*nz+5 entries.
# its fields are Phi, Gz, Cy, Cd, Lk, Kf, zu, zd, u0, y0, y_zero, y_pk, and det0.
# s_f64 has per-ring [z, u, innov] blocks of nz+2 entries, then nz scratch entries.
# s_i64 - [started, state per ring].
_H_N_RINGS = 0           # p_f64 header - N
_H_NZ = 1                # states per ring
_H_NC = 2                # thermal + delay-line states
_H_NW = 3                # disturbance states (1 - d, 2 - d and r)
_H_LATEST = 4            # 1.0 - measurement = latest sample, 0.0 - block mean
_H_CODE_MIN = 5          # heater code range
_H_CODE_MAX = 6
_H_LOCK_PM = 7           # telemetry lock threshold, pm
_LQG_HEADER_LEN = 8
_OP_U0 = 0               # the operating-point scalars at the end of a ring block - u0 (codes), y0 (codes), ...
_OP_Y0 = 1
_N_OP = 5                # u0, y0, y_zero, y_pk, det0_pm
_S_U = 0                 # per-ring s_f64 slots after z - the applied command u (codes) ...
_S_INNOV = 1             # ... and the last innovation (codes)

# p_i64 (from the spec at init)
_IP_N_RINGS = 0
_IP_NZ = 1
_IP_OFF_SAMPLES = 2      # offset of tx.monitor.samples in obs_i64
_IP_OFF_COUNT = 3        # offset of tx.monitor.count
_IP_OFF_VALID = 4        # offset of monitor_valid (-1 - not exposed)
_IP_OFF_OVER = 5         # offset of adc_overrange (-1 - not exposed)
_IP_OFF_APPLIED = 6      # offset of tx.heater.applied (-1 - not exposed)
_IP_OFF_HEATER = 7       # offset of the tx.heater command in act_i64
_IP_M = 8                # most monitor samples per step
_IP_MODE = 9             # 1 - measurement = latest (the only user int)
_N_IP = 10


# Length of one ring's block of the packed design (p_f64).
def _packing_ring_block(
    nz: int,  # nz = nz (1) - augmented states per ring - type int
) -> int:  # return = block_size (entries) - nz^2 + 7*nz + 5 entries of one ring's design block - type int
    # Phi has nz^2 entries, followed by seven nz-vectors and five operating-point scalars.
    return nz * nz + 7 * nz + 5


# the packed design p_f64 of the compiled LQG (layout above).
def _packing_design(
    d: LqgDesign,  # d = design (mixed units) - nominal LQG matrices and gains of every ring - type LqgDesign
    mode_latest: bool,  # mode_latest = latest (1) - measurement uses the latest sample instead of the block mean - type bool
    code_min: float,  # code_min = u_min (codes) - lowest heater code - type float
    code_max: float,  # code_max = u_max (codes) - highest heater code - type float
    lock_pm: float,  # lock_pm = lock_pm (pm) - telemetry lock threshold - type float
) -> np.ndarray:  # return = p_f64 (mixed units) - header followed by one design block per ring - type float64 ndarray, length _LQG_HEADER_LEN + N*block_size
    N, nz = d.Phi.shape[0], d.helper_state_count
    # header followed by one ring block per ring.
    ring_block_size = _packing_ring_block(nz)
    out = np.zeros(_LQG_HEADER_LEN + N * ring_block_size)
    # the header stores the measurement mode as 1.0 for latest and 0.0 for the block mean.
    out[:_LQG_HEADER_LEN] = [N, nz, d.nc, d.nw, 1.0 if mode_latest else 0.0, code_min, code_max, lock_pm]
    # copy each ring's matrices and operating point into its block.
    for n in range(N):
        # ring n's block follows the header and the blocks of the rings before it.
        block_offset = _LQG_HEADER_LEN + n * ring_block_size
        ring_data = np.concatenate([d.Phi[n].reshape(-1), d.Gz[n], d.Cy[n], d.Cd[n], d.Lk[n], d.Kf[n], d.zu[n], d.zd[n],
                              [d.u0[n], d.y0[n], d.y_zero[n], d.y_pk[n], d.det0_pm[n]]])
        out[block_offset:block_offset + ring_block_size] = ring_data
    return out


_SAMPLES = int(ObsId.TX_MONITOR_SAMPLES)
_COUNT = int(ObsId.TX_MONITOR_COUNT)
_VALID = int(ObsId.MONITOR_VALID)
_OVER = int(ObsId.ADC_OVERRANGE)
_APPLIED = int(ObsId.TX_HEATER_APPLIED)
_HEATER = int(ActId.TX_HEATER)


# compiled init - unpack the packed design (user float parameters) and the channel offsets.
@nb.njit(cache=True)
def packing_lqg_initial_arrays(
    spec_i64: np.ndarray,  # spec_i64 = spec_i (mixed units) - packed integer interface header, channel offsets and user integers - type int64 ndarray, length of the packed integer spec
    spec_f64: np.ndarray,  # spec_f64 = spec_f (mixed units) - packed float interface header followed by the packed design - type float64 ndarray, length SPEC_F_HEADER plus the design length
) -> tuple[
    np.ndarray,  # return[0] = p_i64 (mixed units) - ring count, state count, channel offsets, samples per step and mode - type int64 ndarray, length _N_IP
    np.ndarray,  # return[1] = p_f64 (mixed units) - packed design copied from the user float parameters - type float64 ndarray, length of the packed design
    np.ndarray,  # return[2] = s_i64 (1) - started flag followed by one state per ring - type int64 ndarray, length 1 + N
    np.ndarray,  # return[3] = s_f64 (mixed units) - per-ring [z, u, innov] blocks followed by nz scratch entries - type float64 ndarray, length N*(nz + 2) + nz
]:
    # user float parameters follow the SPEC_F header and hold the packed design.
    n_user_f = spec_f64.shape[0] - SPEC_F_HEADER
    pf = np.empty(n_user_f)
    # copy the packed design out of the spec's float parameters.
    for i in range(n_user_f):
        pf[i] = helper_float_controller_parameter(spec_f64, i)
    N = spec_i64[SPEC_I_N_RINGS]
    nz = int(pf[_H_NZ])
    # integer parameters - ring and state counts, then channel offsets in the observation and command arrays.
    pi = np.zeros(_N_IP, np.int64)
    pi[_IP_N_RINGS] = N
    pi[_IP_NZ] = nz
    pi[_IP_OFF_SAMPLES] = helper_sensor_channel_offset(spec_i64, _SAMPLES)
    pi[_IP_OFF_COUNT] = helper_sensor_channel_offset(spec_i64, _COUNT)
    # an optional channel the spec does not expose has offset -1.
    pi[_IP_OFF_VALID] = helper_sensor_channel_offset(spec_i64, _VALID)
    pi[_IP_OFF_OVER] = helper_sensor_channel_offset(spec_i64, _OVER)
    pi[_IP_OFF_APPLIED] = helper_sensor_channel_offset(spec_i64, _APPLIED)
    pi[_IP_OFF_HEATER] = helper_actuator_channel_offset(spec_i64, _HEATER)
    # most monitor samples per step, and the measurement mode from the only user integer.
    pi[_IP_M] = spec_i64[SPEC_I_M]
    pi[_IP_MODE] = helper_integer_controller_parameter(spec_i64, 0)
    s_f = np.zeros(N * (nz + 2) + nz)           # per-ring state, then nz of scratch
    # s_i holds the started flag and one state per ring.
    s_i = np.zeros(1 + N, np.int64)
    return (
        pi,
        pf,
        s_i,
        s_f,
    )


# compiled step (warm start, lock only) - identical arithmetic to KalmanLQG in ST_LOCK.
# o* are the offsets of ring n's design blocks in p_f, and state_offset is the start of its state in s_f.
@nb.njit(cache=True)
def helper_lqg_compiled_step(
    p_i: np.ndarray,  # p_i = p_i64 (mixed units) - ring count, state count, channel offsets, samples per step and mode of one world - type int64 ndarray, length _N_IP
    p_f: np.ndarray,  # p_f = p_f64 (mixed units) - packed header and per-ring design blocks of one world - type float64 ndarray, length of the packed design
    s_i: np.ndarray,  # s_i = s_i64 (1) - started flag followed by one state per ring, updated in place - type int64 ndarray, length 1 + N
    s_f: np.ndarray,  # s_f = s_f64 (mixed units) - per-ring [z, u, innov] blocks and nz scratch entries, updated in place - type float64 ndarray, length N*(nz + 2) + nz
    obs: np.ndarray,  # obs = obs_i64 (channel units) - packed observation of one world - type int64 ndarray, length of the observation layout
    act: np.ndarray,  # act = act_i64 (codes) - packed commands of one world, heater codes written in place - type int64 ndarray, length of the command layout
) -> None:  # return = None - updates the state and writes each locked ring's heater code - type None
    N = p_i[_IP_N_RINGS]
    nz = p_i[_IP_NZ]
    m = p_i[_IP_M]
    latest = p_f[_H_LATEST] > 0.5
    cmin = p_f[_H_CODE_MIN]
    cmax = p_f[_H_CODE_MAX]
    per = nz * nz + 7 * nz + 5                   # _packing_ring_block(nz)
    first = s_i[0] == 0
    # each ring runs its own observer and regulator from its design block.
    for n in range(N):
        # o and the o* offsets locate ring n's Phi, Gz, Cy, Cd, Lk, Kf, zu, zd and operating-point fields in p_f.
        o = _LQG_HEADER_LEN + n * per
        oPhi = o
        oGz = oPhi + nz * nz
        oCy = oGz + nz
        oCd = oCy + nz
        oLk = oCd + nz
        # zu, zd and the operating-point scalars follow the gain vectors.
        oKf = oLk + nz
        ozu = oKf + nz
        ozd = ozu + nz
        o_op = ozd + nz
        # operating-point heater code u0 and monitor code y0.
        u0 = p_f[o_op + _OP_U0]
        y0 = p_f[o_op + _OP_Y0]
        # ring n's [z, u, innov] state block starts at state_offset in s_f.
        state_offset = n * (nz + 2)
        if first:                            # start from the latched register (or u0 when it is not exposed)
            s_f[state_offset + nz + _S_U] = float(obs[p_i[_IP_OFF_APPLIED] + n]) if p_i[_IP_OFF_APPLIED] >= 0 else np.rint(u0)
        # released samples for ring n, and validity from the count and the optional flags.
        sample_count = obs[p_i[_IP_OFF_COUNT] + n]
        ok = sample_count > 0
        # an exposed monitor_valid flag of zero invalidates the sample.
        if p_i[_IP_OFF_VALID] >= 0 and obs[p_i[_IP_OFF_VALID] + n] == 0:
            ok = False
        # an exposed over-range flag invalidates the sample.
        if p_i[_IP_OFF_OVER] >= 0 and obs[p_i[_IP_OFF_OVER] + n] != 0:
            ok = False
        y = 0.0
        # without samples y stays zero and ok is False.
        if sample_count > 0:
            # latest - the last released sample.
            if latest:
                # ring n's samples start at n*m, so its last one is at n*m + count - 1.
                y = float(obs[p_i[_IP_OFF_SAMPLES] + n * m + sample_count - 1])
            else:
                # mean - block mean of the released samples.
                acc = 0.0
                # sum the released samples of ring n.
                for j in range(sample_count):
                    # ring n's samples start at n*m in the sample channel.
                    acc += float(obs[p_i[_IP_OFF_SAMPLES] + n * m + j])
                # divide the sum by the sample count.
                y = acc / sample_count
        # s_i holds the started flag first, then one state per ring.
        state = s_i[1 + n]
        if state == ST_INIT and ok:
            # warm hand-over - steady state that explains y at the applied command
            udev = s_f[state_offset + nz + _S_U] - u0
            gyu = 0.0
            gyd = 0.0
            # monitor gains Cy*zu per code and Cy*zd per pm of disturbance.
            for i in range(nz):
                # accumulate both dot products over the augmented states.
                gyu += p_f[oCy + i] * p_f[ozu + i]
                gyd += p_f[oCy + i] * p_f[ozd + i]
            # disturbance d in pm that explains the monitor deviation left after the command's share.
            disturbance_pm = (y - y0 - gyu * udev) / gyd
            # write the steady state into ring n's estimate.
            for i in range(nz):
                # steady state z = du*zu + d*zd.
                s_f[state_offset + i] = udev * p_f[ozu + i] + disturbance_pm * p_f[ozd + i]
            # the ring is now locked.
            state = ST_LOCK
            s_i[1 + n] = state
        # only locked rings run the observer and regulator - this compiled step implements the warm-start lock only.
        if state != ST_LOCK:
            continue
        # Kalman update
        innov = 0.0
        # the Kalman correction applies only to valid samples.
        if ok:
            predicted_monitor = 0.0
            # predicted monitor deviation Cy*z.
            for i in range(nz):
                # accumulate Cy*z over the augmented states.
                predicted_monitor += p_f[oCy + i] * s_f[state_offset + i]
            # innovation = measurement minus nominal output minus predicted deviation.
            innov = y - y0 - predicted_monitor
            # correct the estimate z += innov*Lk.
            for i in range(nz):
                # correct state i by its Kalman gain.
                s_f[state_offset + i] += innov * p_f[oLk + i]
        # store the innovation for telemetry, zero without a valid sample.
        s_f[state_offset + nz + _S_INNOV] = innov
        # LQG command u = u0 - Kf z, rounded and clipped to the code range
        command_deviation = 0.0
        # command deviation -Kf*z.
        for i in range(nz):
            # subtract the feedback term of state i.
            command_deviation -= p_f[oKf + i] * s_f[state_offset + i]
        # u = u0 - Kf z, rounded to a whole code.
        u = u0 + command_deviation
        u = np.rint(u)
        # clip to the lowest heater code.
        if u < cmin:
            u = cmin
        # clip to the highest heater code.
        if u > cmax:
            u = cmax
        # store the applied command and write it to the heater channel.
        s_f[state_offset + nz + _S_U] = u
        act[p_i[_IP_OFF_HEATER] + n] = np.int64(u)
        # predict - z <- Phi z + Gz (u - u0)
        tmp = s_f[N * (nz + 2):N * (nz + 2) + nz]
        # form the prediction in the scratch entries before overwriting z.
        for i in range(nz):
            acc = 0.0
            # row i of Phi z.
            for j in range(nz):
                # Phi entry (i, j) times state j.
                acc += p_f[oPhi + i * nz + j] * s_f[state_offset + j]
            # add the input term of state i.
            tmp[i] = acc + p_f[oGz + i] * (u - u0)
        # copy the prediction back into ring n's estimate.
        for i in range(nz):
            # state i of ring n's estimate.
            s_f[state_offset + i] = tmp[i]
    s_i[0] = 1


# the compiled LQG (lock only, warm start - flat ABI of mrm.control.api).
# same Params as `KalmanLQG`.
def assembly_compiled_kalman_lqg(
    **params: Any,  # params = params (mixed units) - KalmanLQG.Params field values - type dict of keyword values
) -> "CompiledLqg":  # return = controller (mixed units) - compiled warm-start LQG lock - type CompiledLqg
    # the compiled lock checks and stores the same Params as KalmanLQG.
    return CompiledLqg(params)


# CompiledController whose parameters come from the nominal design at reset (spec-dependent packing).
class CompiledLqg(CompiledController):
    name = "kalman_lqg_c"

    # resolve the KalmanLQG settings and refuse acquisition, which the compiled step does not implement.
    def __init__(
        self: CompiledLqg,  # self = controller (mixed units) - compiled observer and heater feedback settings for the current bank - type CompiledLqg
        params: Mapping[str, Any] | KalmanLQG.Params | None = None,  # params = params (mixed units) - setting values or a Params instance, or None for defaults - type mapping, KalmanLQG.Params or None
        **kw: Any,  # kw = overrides (mixed units) - individual Params fields that replace those in params - type dict of keyword values
    ) -> None:  # return = None - stores the Python design object, settings and compiled entry points on self - type None
        self._py = KalmanLQG(params, **kw)
        p = self._py.params
        # the compiled step implements the warm-start lock only.
        if p.start != "warm" or p.probe_peak:
            raise ValueError("kalman_lqg_c implements the lock (warm start) only; use kalman_lqg for acquisition")
        super().__init__("kalman_lqg_c", packing_lqg_initial_arrays, helper_lqg_compiled_step, latency_ticks=p.latency_ticks)
        self.params = p

    # build the compiled lock from the controller.params mapping.
    @classmethod
    def from_params(
        cls: type[CompiledLqg],  # cls = factory (1) - class constructed by this factory - type type[CompiledLqg]
        params: Mapping[str, Any] | None,  # params = params (mixed units) - controller.params setting values, or None for defaults - type mapping or None
    ) -> "CompiledLqg":  # return = controller (mixed units) - compiled warm-start LQG lock - type CompiledLqg
        # the constructor resolves and checks the settings.
        return cls(params)

    # design the estimator for spec, pack it into the float parameters, then reset the compiled state.
    def reset(
        self: CompiledLqg,  # self = controller (mixed units) - compiled observer and heater feedback settings for the current bank - type CompiledLqg
        spec: ControllerSpec,  # spec = spec (mixed units) - controller channel layout, sensor names and allowed actuator ranges - type ControllerSpec
    ) -> None:  # return = None - stores the design and packed parameters on self - type None
        d = self._py.assembly_estimator_design(spec)
        self.design = d
        self.params_f64 = _packing_design(d, self.params.measurement == "latest", float(spec.heater_dac.code_min),
                                       float(spec.heater_dac.code_max), float(self.params.lock_pm))
        # the one user integer is 1 for the latest-sample measurement and 0 for the block mean.
        self.params_i64 = np.array([1 if self.params.measurement == "latest" else 0], np.int64)
        super().reset(spec)

    # report state, lock, estimated detuning, disturbance and innovation from the packed compiled state.
    # axes - B = worlds, N = rings.
    def telemetry(
        self: CompiledLqg,  # self = controller (mixed units) - compiled observer and heater feedback settings for the current bank - type CompiledLqg
    ) -> dict[str, np.ndarray]:  # return = telemetry (mixed units) - estimator arrays keyed by name - type dict[str, np.ndarray], each shape (B, N)
        d = self.design
        _, _, s_i, s_f = self.state
        B = s_f.shape[0]
        N, nz = d.Phi.shape[0], d.helper_state_count
        # per-ring [z, u, innov] state blocks of every world.
        blk = s_f[:, :N * (nz + 2)].reshape(B, N, nz + 2)
        z = blk[..., :nz]
        # estimated detuning error Cd*z and the lock state of every ring.
        det = np.einsum("nz,bnz->bn", d.Cd, z)
        st = s_i[:, 1:]
        lock = st == ST_LOCK
        return {"state": st.astype(float), "locked": (lock & (np.abs(det) < self.params.lock_pm)).astype(float),
                "detuning_est_pm": np.where(lock, d.det0_pm[None] + det, np.nan), "integrator": z[..., d.nc],
                "innovation_codes": blk[..., nz + 1].copy()}
