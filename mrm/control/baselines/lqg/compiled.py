# Run the observer and regulator on flat arrays at a controller edge.
from __future__ import annotations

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
def _packing_ring_block(nz):
    return nz * nz + 7 * nz + 5


# the packed design p_f64 of the compiled LQG (layout above).
def _packing_design(
    d: LqgDesign,
    mode_latest: bool,
    code_min: float,
    code_max: float,
    lock_pm: float,
) -> np.ndarray:
    N, nz = d.Phi.shape[0], d.helper_state_count
    ring_block_size = _packing_ring_block(nz)
    out = np.zeros(_LQG_HEADER_LEN + N * ring_block_size)
    out[:_LQG_HEADER_LEN] = [N, nz, d.nc, d.nw, 1.0 if mode_latest else 0.0, code_min, code_max, lock_pm]
    for n in range(N):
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
    spec_i64,
    spec_f64,
):
    n_user_f = spec_f64.shape[0] - SPEC_F_HEADER
    pf = np.empty(n_user_f)
    for i in range(n_user_f):
        pf[i] = helper_float_controller_parameter(spec_f64, i)
    N = spec_i64[SPEC_I_N_RINGS]
    nz = int(pf[_H_NZ])
    pi = np.zeros(_N_IP, np.int64)
    pi[_IP_N_RINGS] = N
    pi[_IP_NZ] = nz
    pi[_IP_OFF_SAMPLES] = helper_sensor_channel_offset(spec_i64, _SAMPLES)
    pi[_IP_OFF_COUNT] = helper_sensor_channel_offset(spec_i64, _COUNT)
    pi[_IP_OFF_VALID] = helper_sensor_channel_offset(spec_i64, _VALID)
    pi[_IP_OFF_OVER] = helper_sensor_channel_offset(spec_i64, _OVER)
    pi[_IP_OFF_APPLIED] = helper_sensor_channel_offset(spec_i64, _APPLIED)
    pi[_IP_OFF_HEATER] = helper_actuator_channel_offset(spec_i64, _HEATER)
    pi[_IP_M] = spec_i64[SPEC_I_M]
    pi[_IP_MODE] = helper_integer_controller_parameter(spec_i64, 0)
    s_f = np.zeros(N * (nz + 2) + nz)           # per-ring state, then nz of scratch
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
    p_i,
    p_f,
    s_i,
    s_f,
    obs,
    act,
) -> None:
    N = p_i[_IP_N_RINGS]
    nz = p_i[_IP_NZ]
    m = p_i[_IP_M]
    latest = p_f[_H_LATEST] > 0.5
    cmin = p_f[_H_CODE_MIN]
    cmax = p_f[_H_CODE_MAX]
    per = nz * nz + 7 * nz + 5                   # _packing_ring_block(nz)
    first = s_i[0] == 0
    for n in range(N):
        o = _LQG_HEADER_LEN + n * per
        oPhi = o
        oGz = oPhi + nz * nz
        oCy = oGz + nz
        oCd = oCy + nz
        oLk = oCd + nz
        oKf = oLk + nz
        ozu = oKf + nz
        ozd = ozu + nz
        o_op = ozd + nz
        u0 = p_f[o_op + _OP_U0]
        y0 = p_f[o_op + _OP_Y0]
        state_offset = n * (nz + 2)
        if first:                            # start from the latched register (or u0 when it is not exposed)
            s_f[state_offset + nz + _S_U] = float(obs[p_i[_IP_OFF_APPLIED] + n]) if p_i[_IP_OFF_APPLIED] >= 0 else np.rint(u0)
        sample_count = obs[p_i[_IP_OFF_COUNT] + n]
        ok = sample_count > 0
        if p_i[_IP_OFF_VALID] >= 0 and obs[p_i[_IP_OFF_VALID] + n] == 0:
            ok = False
        if p_i[_IP_OFF_OVER] >= 0 and obs[p_i[_IP_OFF_OVER] + n] != 0:
            ok = False
        y = 0.0
        if sample_count > 0:
            if latest:
                y = float(obs[p_i[_IP_OFF_SAMPLES] + n * m + sample_count - 1])
            else:
                acc = 0.0
                for j in range(sample_count):
                    acc += float(obs[p_i[_IP_OFF_SAMPLES] + n * m + j])
                y = acc / sample_count
        state = s_i[1 + n]
        if state == ST_INIT and ok:
            # warm hand-over - steady state that explains y at the applied command
            udev = s_f[state_offset + nz + _S_U] - u0
            gyu = 0.0
            gyd = 0.0
            for i in range(nz):
                gyu += p_f[oCy + i] * p_f[ozu + i]
                gyd += p_f[oCy + i] * p_f[ozd + i]
            disturbance_pm = (y - y0 - gyu * udev) / gyd
            for i in range(nz):
                s_f[state_offset + i] = udev * p_f[ozu + i] + disturbance_pm * p_f[ozd + i]
            state = ST_LOCK
            s_i[1 + n] = state
        if state != ST_LOCK:
            continue
        # Kalman update
        innov = 0.0
        if ok:
            predicted_monitor = 0.0
            for i in range(nz):
                predicted_monitor += p_f[oCy + i] * s_f[state_offset + i]
            innov = y - y0 - predicted_monitor
            for i in range(nz):
                s_f[state_offset + i] += innov * p_f[oLk + i]
        s_f[state_offset + nz + _S_INNOV] = innov
        # LQG command u = u0 - Kf z, rounded and clipped to the code range
        command_deviation = 0.0
        for i in range(nz):
            command_deviation -= p_f[oKf + i] * s_f[state_offset + i]
        u = u0 + command_deviation
        u = np.rint(u)
        if u < cmin:
            u = cmin
        if u > cmax:
            u = cmax
        s_f[state_offset + nz + _S_U] = u
        act[p_i[_IP_OFF_HEATER] + n] = np.int64(u)
        # predict - z <- Phi z + Gz (u - u0)
        tmp = s_f[N * (nz + 2):N * (nz + 2) + nz]
        for i in range(nz):
            acc = 0.0
            for j in range(nz):
                acc += p_f[oPhi + i * nz + j] * s_f[state_offset + j]
            tmp[i] = acc + p_f[oGz + i] * (u - u0)
        for i in range(nz):
            s_f[state_offset + i] = tmp[i]
    s_i[0] = 1


# the compiled LQG (lock only, warm start - flat ABI of mrm.control.api).
# same Params as `KalmanLQG`.
def assembly_compiled_kalman_lqg(**params) -> "CompiledLqg":
    return CompiledLqg(params)


# CompiledController whose parameters come from the nominal design at reset (spec-dependent packing).
class CompiledLqg(CompiledController):
    name = "kalman_lqg_c"

    def __init__(
        self: CompiledLqg,  # self = controller (mixed units) - compiled observer and heater feedback settings for the current bank - type CompiledLqg
        params=None,
        **kw,
    ) -> None:
        self._py = KalmanLQG(params, **kw)
        p = self._py.params
        if p.start != "warm" or p.probe_peak:
            raise ValueError("kalman_lqg_c implements the lock (warm start) only; use kalman_lqg for acquisition")
        super().__init__("kalman_lqg_c", packing_lqg_initial_arrays, helper_lqg_compiled_step, latency_ticks=p.latency_ticks)
        self.params = p

    @classmethod
    def from_params(
        cls: type[CompiledLqg],  # cls = factory (1) - class constructed by this factory - type type[CompiledLqg]
        params,
    ) -> "CompiledLqg":
        return cls(params)

    def reset(
        self: CompiledLqg,  # self = controller (mixed units) - compiled observer and heater feedback settings for the current bank - type CompiledLqg
        spec: ControllerSpec,  # spec = spec (mixed units) - controller channel layout, sensor names and allowed actuator ranges - type ControllerSpec
    ) -> None:
        d = self._py.assembly_estimator_design(spec)
        self.design = d
        self.params_f64 = _packing_design(d, self.params.measurement == "latest", float(spec.heater_dac.code_min),
                                       float(spec.heater_dac.code_max), float(self.params.lock_pm))
        self.params_i64 = np.array([1 if self.params.measurement == "latest" else 0], np.int64)
        super().reset(spec)

    def telemetry(
        self: CompiledLqg,  # self = controller (mixed units) - compiled observer and heater feedback settings for the current bank - type CompiledLqg
    ) -> dict[str, np.ndarray]:
        d = self.design
        _, _, s_i, s_f = self.state
        B = s_f.shape[0]
        N, nz = d.Phi.shape[0], d.helper_state_count
        blk = s_f[:, :N * (nz + 2)].reshape(B, N, nz + 2)
        z = blk[..., :nz]
        det = np.einsum("nz,bnz->bn", d.Cd, z)
        st = s_i[:, 1:]
        lock = st == ST_LOCK
        return {"state": st.astype(float), "locked": (lock & (np.abs(det) < self.params.lock_pm)).astype(float),
                "detuning_est_pm": np.where(lock, d.det0_pm[None] + det, np.nan), "integrator": z[..., d.nc],
                "innovation_codes": blk[..., nz + 1].copy()}
