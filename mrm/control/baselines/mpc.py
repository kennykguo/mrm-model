# choose heater commands by predicting nominal detuning under code and slew constraints.
# LinearMPC inherits KalmanLQG's estimator, delay states, acquisition, and knowledge restrictions.
# it replaces the feedback law with a finite-horizon quadratic program.
# CompiledMpc implements the warm-start lock path.
# both use unsampled nominal models, never Truth.
# model_predictive/design.py defines U and states the prediction, cost, constraints and move blocking.
# apply only the first command and solve again next update.
# commands already in flight live in the delayed state.
# model_predictive.design.assembly_mpc_design builds prediction/QP matrices.
# model_predictive.box_qp.solver_admm_box_qp solves per-ring problems with independent stopping.
# _helper_qp_bounds encodes code/slew limits.
# _helper_heater_command warm-starts, solves, and applies the first move.
# round and limit again before prediction.
# telemetry reports solver iterations/residual and active limits.
from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numba as nb
import numpy as np

from mrm.control import models as linear_models
from mrm.control.api import (
    SPEC_F_HEADER, SPEC_I_M, SPEC_I_N_RINGS, CompiledController, ControllerSpec, helper_actuator_channel_offset, helper_sensor_channel_offset, helper_float_controller_parameter,
    helper_integer_controller_parameter,
)
from mrm.control.baselines.kalman_lqg import (
    _APPLIED, _COUNT, _H_CODE_MAX, _H_CODE_MIN, _H_LATEST, _H_NZ, _HEATER, _IP_M, _IP_MODE, _IP_N_RINGS, _IP_NZ,
    _IP_OFF_APPLIED, _IP_OFF_COUNT, _IP_OFF_HEATER, _IP_OFF_OVER, _IP_OFF_SAMPLES, _IP_OFF_VALID, _N_IP, _N_OP,
    _OP_U0, _OP_Y0, _OVER, _S_INNOV, _S_U, _SAMPLES, _VALID, ST_INIT, ST_LOCK, KalmanLQG, LqgDesign,
)
from mrm.control.baselines.model_predictive.box_qp import solver_admm_box_qp
from mrm.control.baselines.model_predictive.design import MpcDesign, assembly_mpc_design
from mrm.control.registry import assembly_register_controller

__all__ = ["LinearMPC", "CompiledMpc"]


# Python controller

# use the shared Kalman estimator with constrained finite-horizon heater control.
# inherit target, acquisition, and estimator tuning from KalmanLQG.
# Params adds horizon length, number of free moves, move penalty, code margin, slew limit, and ADMM tuning.
# QP diagnostics report the finite-iteration solve.
# a low residual describes optimization convergence, not proof that the physical ring remains locked.
@assembly_register_controller("mpc")
class LinearMPC(KalmanLQG):
    name = "mpc"

    @dataclass
    class Params(KalmanLQG.Params):
        horizon_steps: int = 20               # Np - prediction horizon, steps
        control_moves: int = 4                # Nu - free moves (move blocking)
        r_du_codes: float = 40.0              # move penalty scale (codes per step)
        slew_codes_per_step: float = 500.0    # design slew limit (codes per controller step)
        code_margin: int = 0                  # keep the commands this many codes inside the DAC range
        qp_max_iter: int = 100                # ADMM iteration limit
        qp_tol: float = 1e-3                  # codes (primal) and cost units (dual)
        qp_rho_scale: float = 0.1             # ADMM rho = qp_rho_scale x mean(diag(P))
        qp_alpha: float = 1.6                 # ADMM relaxation

    # build nominal estimator/QP matrices and select a whole-code slew limit.
    # use the smaller of the design slew and finite positive hardware slew times controller period.
    # floor to whole codes, with a minimum of one, so rounding cannot violate a fractional software limit.
    # default design limit is 500 codes per update.
    # an unverified textbook estimate of 720–830 codes/ms at 2000 degC/s is only about eight codes per 10 us update.
    def assembly_mpc_controller_design(
        self: LinearMPC,  # self = controller (mixed units) - state estimate and constrained heater command for each ring - type LinearMPC
        spec: ControllerSpec,  # spec = spec (mixed units) - controller channel layout, sensor names and allowed actuator ranges - type ControllerSpec
    ) -> MpcDesign:  # return = design (mixed units) - per-ring prediction, cost and ADMM matrices with the LQG estimator - type MpcDesign

        params = self.params
        lqg = self.assembly_estimator_design(spec)
        slew = float(params.slew_codes_per_step)
        # read the nominal hardware slew in codes per second when the config provides it.
        try:
            hardware_slew = linear_models._helper_config_si_value(spec.nominal, "ring.heater.slew_codes_per_s", None)
        except Exception:      # noqa: BLE001
            # an unreadable value leaves only the design slew.
            hardware_slew = None
        # use the smaller of the design slew and finite positive hardware slew times controller period.
        if hardware_slew is not None and np.isfinite(hardware_slew) and hardware_slew > 0:
            # hardware slew per update = codes per second x controller period.
            slew = min(slew, float(hardware_slew) * spec.helper_period_s)
        # commands are whole codes - a fractional limit would let the rounded command step past it (Python path) or leave a fractional command in the compiled filter state - floor it (at least 1 code per step)
        slew = max(1.0, math.floor(slew + 1e-9))
        # build the prediction and QP matrices on the estimator design with the Params horizons and weights.
        return assembly_mpc_design(lqg, Np=params.horizon_steps, Nu=params.control_moves, q_pm=params.q_pm,
            r_codes=params.r_du_codes,
                          slew_codes=slew, rho_scale=params.qp_rho_scale, alpha=params.qp_alpha)

    # design the MPC before the KalmanLQG reset, then clear the QP warm starts and diagnostics of every ring.
    def reset(
        self: LinearMPC,  # self = controller (mixed units) - state estimate and constrained heater command for each ring - type LinearMPC
        spec: ControllerSpec,  # spec = spec (mixed units) - controller channel layout, sensor names and allowed actuator ranges - type ControllerSpec
    ) -> None:  # return = None - stores the MPC design, QP warm starts and diagnostics on self - type None
        self.mpc = md = self.assembly_mpc_controller_design(spec)
        super().reset(spec)
        B, N = spec.n_batch, spec.n_rings
        Nu = md.Nu
        # QP solution x (Nu), and z and dual y over the 2*Nu rows of [U, D*U], per world and ring.
        self._x = np.zeros((B, N, Nu))
        self._zq = np.zeros((B, N, 2 * Nu))
        self._yq = np.zeros((B, N, 2 * Nu))
        # lock history and QP diagnostics start cleared.
        self._was_locked = np.zeros((B, N), bool)
        self.qp_iter = np.zeros((B, N), np.int64)
        self.qp_res = np.zeros((B, N))
        self.slew_active = np.zeros((B, N), bool)
        self.bound_active = np.zeros((B, N), bool)

    # KalmanLQG.reset calls this - reuse the estimator part of the MPC design
    def assembly_estimator_design(
        self: LinearMPC,  # self = controller (mixed units) - state estimate and constrained heater command for each ring - type LinearMPC
        spec: ControllerSpec,  # spec = spec (mixed units) - controller channel layout, sensor names and allowed actuator ranges - type ControllerSpec
    ) -> LqgDesign:  # return = design (mixed units) - per-ring augmented model, Kalman gain and regulator gain - type LqgDesign
        md = getattr(self, "mpc", None)
        # an MPC design already built for this spec supplies its estimator.
        if md is not None and getattr(self, "_mpc_spec", None) is spec:
            return md.lqg
        # otherwise remember the spec and design the estimator as KalmanLQG does.
        self._mpc_spec = spec
        return super().assembly_estimator_design(spec)

    # return lower/upper boxes on [U, D*U] plus previous command deviation.
    # U uses code_min/max with margin, relative to u0.
    # D*U bounds successive moves by slew.
    # its first entry is U0, so offset that row's limits by the previous command deviation.
    # axes - B = worlds, N = rings.
    def _helper_qp_bounds(
        self: LinearMPC,  # self = controller (mixed units) - state estimate and constrained heater command for each ring - type LinearMPC
    ) -> tuple[
        np.ndarray,  # return[0] = lo (codes) - lower boxes on [U, D*U] - type float64 ndarray, shape (B, N, 2*Nu)
        np.ndarray,  # return[1] = hi (codes) - upper boxes on [U, D*U] - type float64 ndarray, shape (B, N, 2*Nu)
        np.ndarray,  # return[2] = u_prev (codes) - previous command deviation from u0 - type float64 ndarray, shape (B, N)
    ]:
        mpc_design = self.mpc
        estimator_design = mpc_design.lqg
        params = self.params
        Nu = mpc_design.Nu
        # U uses code_min/max with margin, relative to u0.
        lower_codes = self.code_min + params.code_margin - estimator_design.u0[None]
        upper_codes = self.code_max - params.code_margin - estimator_design.u0[None]
        previous_deviation = self.u - estimator_design.u0[None]
        lo = np.empty(self.u.shape + (2 * Nu,))
        hi = np.empty(self.u.shape + (2 * Nu,))
        # the first Nu rows bound U, the next Nu rows bound D*U by slew.
        lo[..., :Nu] = lower_codes[..., None]
        hi[..., :Nu] = upper_codes[..., None]
        lo[..., Nu:] = -mpc_design.slew
        hi[..., Nu:] = mpc_design.slew
        # the first D*U entry is U0, so offset that row's limits by the previous command deviation.
        lo[..., Nu] += previous_deviation
        hi[..., Nu] += previous_deviation
        return (
            lo,
            hi,
            previous_deviation,
        )

    # solve the QP and return its first rounded, slew-limited heater command.
    # shift the previous solution forward for a warm start.
    # newly locked rings instead start by holding the last command and clearing dual state.
    # retain solutions only for locked rings.
    # record iteration count and largest residual.
    # apply code/slew limits again after rounding.
    # KalmanLQG's caller performs the final hardware-range clip before predicting with the command.
    # axes - B = worlds, N = rings.
    def _helper_heater_command(
        self: LinearMPC,  # self = controller (mixed units) - state estimate and constrained heater command for each ring - type LinearMPC
        lock: np.ndarray,  # lock = locked (1) - rings in ST_LOCK - type bool ndarray, shape (B, N)
    ) -> np.ndarray:  # return = u (codes) - rounded, slew-limited heater command before the caller's code-range clip - type float64 ndarray, shape (B, N)
        mpc_design = self.mpc
        estimator_design = mpc_design.lqg
        params = self.params
        lo, hi, previous_deviation = self._helper_qp_bounds()
        # q = Fq*z + gprev*u_prev for every world and ring.
        q = np.einsum("nuz,bnz->bnu", mpc_design.Fq, self.z) + mpc_design.gprev[None] * previous_deviation[..., None]
        # warm start - shift the previous solution by one move
        initial_moves = np.concatenate([self._x[..., 1:], self._x[..., -1:]], axis=-1)
        fresh = lock & ~self._was_locked          # a newly locked ring starts from "hold the command"
        # newly locked and unlocked rings start by holding the last command, and newly locked rings clear the dual state.
        initial_moves = np.where(fresh[..., None] | ~lock[..., None], previous_deviation[..., None], initial_moves)
        initial_dual = np.where(fresh[..., None], 0.0, self._yq)
        self._was_locked = lock.copy()
        x, zq, yq, iterations, primal_residual, dual_residual = solver_admm_box_qp(mpc_design.P[None], q, mpc_design.A, lo,
            hi, mpc_design.Minv[None], mpc_design.rho[None], mpc_design.sigma,
                                            mpc_design.alpha, x0=initial_moves, z0=None, y0=initial_dual,
                                                max_iter=params.qp_max_iter,
                                            tol=params.qp_tol)
        # retain solutions only for locked rings, and record iteration count and largest residual.
        self._x = np.where(lock[..., None], x, self._x)
        self._yq = np.where(lock[..., None], yq, self._yq)
        self.qp_iter = np.where(lock, iterations, 0)
        self.qp_res = np.where(lock, np.maximum(primal_residual, dual_residual), 0.0)
        # apply only the first command - u = u0 + U0.
        u = estimator_design.u0[None] + x[..., 0]
        # exact limits after rounding (the caller rounds and clips to the code range)
        u = np.clip(np.rint(u), self.u - mpc_design.slew, self.u + mpc_design.slew)
        # flag commands within half a code of the slew or code limits as active limits.
        tol = 0.5
        self.slew_active = lock & (np.abs(u - self.u) >= mpc_design.slew - tol)
        self.bound_active = lock & ((u <= self.code_min + params.code_margin + tol) |
                                    (u >= self.code_max - params.code_margin - tol))
        return u

    # add the QP iteration count, residual and active slew and code limits to the KalmanLQG telemetry.
    # axes - B = worlds, N = rings.
    def telemetry(
        self: LinearMPC,  # self = controller (mixed units) - state estimate and constrained heater command for each ring - type LinearMPC
    ) -> dict[str, np.ndarray]:  # return = telemetry (mixed units) - estimator, regulator and QP arrays keyed by name - type dict[str, np.ndarray], each shape (B, N)
        telemetry = super().telemetry()
        telemetry["qp_iterations"] = self.qp_iter.astype(float)
        telemetry["qp_residual"] = self.qp_res.astype(float)
        telemetry["slew_active"] = self.slew_active.astype(float)
        telemetry["bound_active"] = self.bound_active.astype(float)
        return telemetry


# compiled port - array layout

# p_f64 (the packed design) - the LQG header (kalman_lqg _H_*), the MPC slots below, then one block per ring of _packing_mpc_ring_block(nz, Nu) entries - the LQG ring block (Phi, Gz, Cy, Cd, Lk, Kf, zu, zd, u0 y0 y_zero y_pk det0), then Fq (Nu*nz), gprev (Nu), Minv (Nu*Nu), rho.
# p_i64 - as kalman_lqg (_IP_*).
# s_f64 per ring - z (nz), u, innov, x (Nu), yq (2 Nu), then the scratch of helper_mpc_compiled_step.
# s_i64 - [started, state per ring, ADMM iterations per ring].
_H_NP = 8                # prediction horizon Np
_H_NU = 9                # free moves Nu
_H_SLEW = 10             # slew limit, codes per step
_H_SIGMA = 11            # ADMM sigma
_H_ALPHA = 12            # ADMM relaxation
_H_MAX_ITER = 13         # ADMM iteration limit
_H_TOL = 14              # ADMM stop tolerance
_H_MARGIN = 15           # code_margin
_MPC_HEADER_LEN = 16


# Length of one ring's block of the packed MPC design (p_f64).
def _packing_mpc_ring_block(
    nz: int,  # nz = nz (1) - augmented states per ring - type int
    nu: int,  # nu = Nu (1) - free moves - type int
) -> int:  # return = block_size (entries) - entries of one ring's block of the packed MPC design - type int
    # the LQG ring block (nz^2 + 7*nz + 5), then Fq (Nu*nz), gprev (Nu), Minv (Nu*Nu) and rho (1).
    return nz * nz + 7 * nz + 5 + nu * nz + nu + nu * nu + 1


# the packed design p_f64 of the compiled MPC (layout above).
def _packing_mpc(
    md: MpcDesign,  # md = design (mixed units) - MPC matrices and LQG estimator of every ring - type MpcDesign
    mode_latest: bool,  # mode_latest = latest (1) - measurement uses the latest sample instead of the block mean - type bool
    code_min: float,  # code_min = u_min (codes) - lowest heater code - type float
    code_max: float,  # code_max = u_max (codes) - highest heater code - type float
    lock_pm: float,  # lock_pm = lock_pm (pm) - telemetry lock threshold - type float
    max_iter: int,  # max_iter = iterations (1) - ADMM iteration limit - type int
    tol: float,  # tol = tol (codes and cost units) - ADMM stop tolerance on the primal and dual residuals - type float
    code_margin: float,  # code_margin = margin (codes) - distance kept inside the DAC range - type float
) -> np.ndarray:  # return = p_f64 (mixed units) - header followed by one design block per ring - type float64 ndarray, length _MPC_HEADER_LEN + N*block_size
    d = md.lqg
    N, nz, nu = d.Phi.shape[0], d.helper_state_count, md.Nu
    # the header precedes N ring blocks of the same size.
    ring_block_size = _packing_mpc_ring_block(nz, nu)
    out = np.zeros(_MPC_HEADER_LEN + N * ring_block_size)
    # header in _H_* slot order, with the measurement mode as 1.0 for latest and 0.0 for the block mean.
    out[:_MPC_HEADER_LEN] = [N, nz, d.nc, d.nw, 1.0 if mode_latest else 0.0, code_min, code_max, lock_pm, md.Np, nu,
                             md.slew, md.sigma, md.alpha, max_iter, tol, code_margin]
    # each ring's block follows the header in ring order.
    for n in range(N):
        # ring n's block starts after the header and n earlier blocks.
        block_offset = _MPC_HEADER_LEN + n * ring_block_size
        ring_data = np.concatenate([d.Phi[n].reshape(-1), d.Gz[n], d.Cy[n], d.Cd[n], d.Lk[n], d.Kf[n], d.zu[n], d.zd[n],
                              [d.u0[n], d.y0[n], d.y_zero[n], d.y_pk[n], d.det0_pm[n]],
                              md.Fq[n].reshape(-1), md.gprev[n], md.Minv[n].reshape(-1), [md.rho[n]]])
        out[block_offset:block_offset + ring_block_size] = ring_data
    return out


# compiled port - functions

# compiled init - unpack the packed design and the channel offsets.
@nb.njit(cache=True)
def packing_mpc_initial_arrays(
    spec_i64: np.ndarray,  # spec_i64 = spec_i (mixed units) - packed integer interface header, channel offsets and user integers - type int64 ndarray, length of the packed integer spec
    spec_f64: np.ndarray,  # spec_f64 = spec_f (mixed units) - packed float interface header followed by the packed design - type float64 ndarray, length SPEC_F_HEADER plus the design length
) -> tuple[
    np.ndarray,  # return[0] = p_i64 (mixed units) - ring count, state count, channel offsets, samples per step and mode - type int64 ndarray, length _N_IP
    np.ndarray,  # return[1] = p_f64 (mixed units) - packed design copied from the user float parameters - type float64 ndarray, length of the packed design
    np.ndarray,  # return[2] = s_i64 (1) - started flag, one state per ring, then ADMM iterations per ring - type int64 ndarray, length 1 + 2*N
    np.ndarray,  # return[3] = s_f64 (mixed units) - per-ring [z, u, innov, x, yq] blocks followed by nz + 11*Nu scratch entries - type float64 ndarray, length N*(nz + 2 + 3*Nu) + nz + 11*Nu
]:
    # user float parameters follow the SPEC_F header and hold the packed design.
    n_user_f = spec_f64.shape[0] - SPEC_F_HEADER
    pf = np.empty(n_user_f)
    # copy the packed design out of the spec's float parameters.
    for i in range(n_user_f):
        pf[i] = helper_float_controller_parameter(spec_f64, i)
    N = spec_i64[SPEC_I_N_RINGS]
    nz = int(pf[_H_NZ])
    nu = int(pf[_H_NU])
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
    s_f = np.zeros(N * (nz + 2 + 3 * nu) + nz + 11 * nu)        # per-ring state, then scratch
    s_i = np.zeros(1 + 2 * N, np.int64)                         # started, state per ring, iterations per ring
    return (
        pi,
        pf,
        s_i,
        s_f,
    )


# compiled step (warm start, lock only) - Kalman update as kalman_lqg, then the ADMM QP of LinearMPC (per-ring stopping rule, as solver_admm_box_qp).
# o* index ring n's design blocks in p_f.
# state_offset, solution_offset, and dual_offset select its estimator state, QP solution, and QP dual in s_f.
@nb.njit(cache=True)
def helper_mpc_compiled_step(
    p_i: np.ndarray,  # p_i = p_i64 (mixed units) - ring count, state count, channel offsets, samples per step and mode of one world - type int64 ndarray, length _N_IP
    p_f: np.ndarray,  # p_f = p_f64 (mixed units) - packed header and per-ring design blocks of one world - type float64 ndarray, length of the packed design
    s_i: np.ndarray,  # s_i = s_i64 (1) - started flag, one state per ring and ADMM iterations per ring, updated in place - type int64 ndarray, length 1 + 2*N
    s_f: np.ndarray,  # s_f = s_f64 (mixed units) - per-ring [z, u, innov, x, yq] blocks and scratch, updated in place - type float64 ndarray, length N*(nz + 2 + 3*Nu) + nz + 11*Nu
    obs: np.ndarray,  # obs = obs_i64 (channel units) - packed observation of one world - type int64 ndarray, length of the observation layout
    act: np.ndarray,  # act = act_i64 (codes) - packed commands of one world, heater codes written in place - type int64 ndarray, length of the command layout
) -> None:  # return = None - updates the state and writes each locked ring's heater code - type None
    # unpack the ring and state counts, samples per step, measurement mode and heater code range.
    N = p_i[_IP_N_RINGS]
    nz = p_i[_IP_NZ]
    m = p_i[_IP_M]
    latest = p_f[_H_LATEST] > 0.5
    cmin = p_f[_H_CODE_MIN]
    cmax = p_f[_H_CODE_MAX]
    # unpack the free moves, slew limit and ADMM settings.
    nu = int(p_f[_H_NU])
    slew = p_f[_H_SLEW]
    sigma = p_f[_H_SIGMA]
    alpha = p_f[_H_ALPHA]
    max_iter = int(p_f[_H_MAX_ITER])
    tol = p_f[_H_TOL]
    # code margin, the design block size per ring and the state block size per ring.
    margin = p_f[_H_MARGIN]
    per = nz * nz + 7 * nz + 5 + nu * nz + nu + nu * nu + 1     # _packing_mpc_ring_block(nz, nu)
    sper = nz + 2 + 3 * nu
    # scratch after the per-ring state - tmp (nz), q, rhs, xt (nu each), zt, lo, hi, zq (2 nu each)
    scr = N * sper
    tmp = s_f[scr:scr + nz]
    q = s_f[scr + nz:scr + nz + nu]
    rhs = s_f[scr + nz + nu:scr + nz + 2 * nu]
    xt = s_f[scr + nz + 2 * nu:scr + nz + 3 * nu]
    zt = s_f[scr + nz + 3 * nu:scr + nz + 5 * nu]
    # the box and auxiliary views of 2*Nu entries each.
    lo = s_f[scr + nz + 5 * nu:scr + nz + 7 * nu]
    hi = s_f[scr + nz + 7 * nu:scr + nz + 9 * nu]
    zq = s_f[scr + nz + 9 * nu:scr + nz + 11 * nu]
    first = s_i[0] == 0
    # each ring runs its own observer and QP from its design block.
    for n in range(N):
        # o and the o* offsets locate ring n's Phi, Gz, Cy, Cd, Lk, Kf, zu, zd and operating-point fields in p_f.
        o = _MPC_HEADER_LEN + n * per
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
        # Fq, gprev, Minv and rho follow the LQG ring block.
        oFq = o_op + _N_OP
        ogp = oFq + nu * nz
        oMi = ogp + nu
        orho = oMi + nu * nu
        # operating-point heater code u0 and monitor code y0, and this ring's ADMM rho.
        u0 = p_f[o_op + _OP_U0]
        y0 = p_f[o_op + _OP_Y0]
        rho = p_f[orho]
        # ring n's [z, u, innov] block, then its QP solution x (Nu) and dual yq (2*Nu).
        state_offset = n * sper
        solution_offset = state_offset + nz + 2
        dual_offset = solution_offset + nu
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
        # a valid sample in ST_INIT starts the warm hand-over.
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
            for i in range(nu):              # the previous solution of a newly locked ring - hold the command
                s_f[solution_offset + i] = udev
        # only locked rings run the observer and QP - this compiled step implements the warm-start lock only.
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
        # QP - q = Fq z + gprev uprev, boxes on concat(U,D@U)
        uprev = s_f[state_offset + nz + _S_U] - u0
        # q has one entry per free move.
        for i in range(nu):
            acc = 0.0
            # row i of Fq*z.
            for j in range(nz):
                # Fq entry (i, j) times state j.
                acc += p_f[oFq + i * nz + j] * s_f[state_offset + j]
            # add the previous-command term gprev_i*u_prev.
            q[i] = acc + p_f[ogp + i] * uprev
        # U uses code_min/max with margin relative to u0, and D*U is bounded by slew.
        for i in range(nu):
            # code box of move i relative to u0.
            lo[i] = cmin + margin - u0
            hi[i] = cmax - margin - u0
            lo[nu + i] = -slew
            hi[nu + i] = slew
        # the first D*U entry is U0, so offset that row's limits by the previous command deviation.
        lo[nu] += uprev
        hi[nu] += uprev
        # warm start - the previous solution shifted by one move
        for i in range(nu - 1):
            # move i takes the previous solution's move i + 1, and the last move is kept.
            s_f[solution_offset + i] = s_f[solution_offset + i + 1]
        for i in range(nu):                  # z0 = clip(A x0)
            v = s_f[solution_offset + i]
            zq[i] = min(max(v, lo[i]), hi[i])
            # row Nu + i of A*x0 is the first difference x_i - x_(i-1), with x_(-1) = 0.
            dv = v - (s_f[solution_offset + i - 1] if i > 0 else 0.0)
            zq[nu + i] = min(max(dv, lo[nu + i]), hi[nu + i])
        it_done = 0
        # iteration limits can return an approximate solution.
        for it in range(1, max_iter + 1):
            it_done = it
            for i in range(nu):              # rhs = sigma x - q + A'(rho z - y), A = vstack(I,D)
                v = rho * zq[i] - s_f[dual_offset + i]
                v += rho * zq[nu + i] - s_f[dual_offset + nu + i]
                # column i of D also has -1 in row i + 1.
                if i + 1 < nu:
                    # subtract the next difference row's term.
                    v += -(rho * zq[nu + i + 1] - s_f[dual_offset + nu + i + 1])
                # rhs_i = sigma*x_i - q_i + (A.T*(rho*z - y))_i.
                rhs[i] = sigma * s_f[solution_offset + i] - q[i] + v
            # xt = Minv*rhs.
            for i in range(nu):
                acc = 0.0
                # row i of Minv*rhs.
                for j in range(nu):
                    # Minv entry (i, j) times rhs entry j.
                    acc += p_f[oMi + i * nu + j] * rhs[j]
                xt[i] = acc
            for i in range(nu):              # x_new, z~ = A xt
                zt[i] = xt[i]
                # first difference of xt, with xt_(-1) = 0.
                zt[nu + i] = xt[i] - (xt[i - 1] if i > 0 else 0.0)
            # over-relax x by alpha.
            for i in range(nu):
                # x_new = alpha*xt + (1 - alpha)*x.
                s_f[solution_offset + i] = alpha * xt[i] + (1.0 - alpha) * s_f[solution_offset + i]
            for i in range(2 * nu):          # zr, z_new, y_new - zt <- z_new - z_old
                zr = alpha * zt[i] + (1.0 - alpha) * zq[i]
                zn = min(max(zr + s_f[dual_offset + i] / rho, lo[i]), hi[i])
                # dual ascent step y += rho*(zr - z_new), then keep z_new - z_old in zt.
                s_f[dual_offset + i] = s_f[dual_offset + i] + rho * (zr - zn)
                zt[i] = zn - zq[i]
                zq[i] = zn
            rd = 0.0                         # dual residual max|rho A'(z_new - z_old)|
            # row i of A.T*(z_new - z_old).
            for i in range(nu):
                # the identity row and difference row i both contribute to entry i.
                v = zt[i] + zt[nu + i]
                # column i of D also has -1 in row i + 1.
                if i + 1 < nu:
                    # subtract the next difference row's change.
                    v += -zt[nu + i + 1]
                # scale the entry by rho and take its magnitude.
                v = abs(rho * v)
                # keep the largest entry.
                if v > rd:
                    rd = v
            rp = 0.0                         # primal residual max|A x - z|
            # identity rows and first-difference rows of A*x - z.
            for i in range(nu):
                # identity row i - abs(x_i - z_i).
                v = abs(s_f[solution_offset + i] - zq[i])
                # keep the largest identity-row entry.
                if v > rp:
                    rp = v
                # first difference of x, with x_(-1) = 0.
                dx = s_f[solution_offset + i] - (s_f[solution_offset + i - 1] if i > 0 else 0.0)
                v = abs(dx - zq[nu + i])
                # keep the largest difference-row entry.
                if v > rp:
                    rp = v
            # stop when both residuals are below absolute tol.
            if rp < tol and rd < tol:
                break
        # record the iterations after the per-ring states.
        s_i[1 + N + n] = it_done
        # the first move, rounded, then the slew window and the code range
        u = np.rint(u0 + s_f[solution_offset])
        u_last = s_f[state_offset + nz + _S_U]
        # limit the fall to slew codes below the last command.
        if u < u_last - slew:
            # the lowest command the slew window allows.
            u = u_last - slew
        # limit the rise to slew codes above the last command.
        if u > u_last + slew:
            # the highest command the slew window allows.
            u = u_last + slew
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


# compiled controller

# compiled MPC (lock only, warm start - flat ABI of mrm.control.api).
# same Params as `LinearMPC`.
class CompiledMpc(CompiledController):
    name = "mpc_c"

    # resolve the LinearMPC settings and refuse acquisition, which the compiled step does not implement.
    def __init__(
        self: CompiledMpc,  # self = controller (mixed units) - compiled bank of finite-horizon heater controllers - type CompiledMpc
        params: Mapping[str, Any] | LinearMPC.Params | None = None,  # params = params (mixed units) - setting values or a Params instance, or None for defaults - type mapping, LinearMPC.Params or None
        **kw: Any,  # kw = overrides (mixed units) - individual Params fields that replace those in params - type dict of keyword values
    ) -> None:  # return = None - stores the Python design object, settings and compiled entry points on self - type None
        self._py = LinearMPC(params, **kw)
        p = self._py.params
        # the compiled step implements the warm-start lock only.
        if p.start != "warm" or p.probe_peak:
            raise ValueError("mpc_c implements the lock (warm start) only; use mpc for acquisition")
        super().__init__("mpc_c", packing_mpc_initial_arrays, helper_mpc_compiled_step, latency_ticks=p.latency_ticks)
        self.params = p

    # build the compiled MPC from the controller.params mapping.
    @classmethod
    def from_params(
        cls: type[CompiledMpc],  # cls = factory (1) - class constructed by this factory - type type[CompiledMpc]
        params: Mapping[str, Any] | None,  # params = params (mixed units) - controller.params setting values, or None for defaults - type mapping or None
    ) -> "CompiledMpc":  # return = controller (mixed units) - compiled warm-start MPC lock - type CompiledMpc
        # the constructor resolves and checks the settings.
        return cls(params)

    # design the MPC for spec, pack it into the float parameters, then reset the compiled state.
    def reset(
        self: CompiledMpc,  # self = controller (mixed units) - compiled bank of finite-horizon heater controllers - type CompiledMpc
        spec: ControllerSpec,  # spec = spec (mixed units) - controller channel layout, sensor names and allowed actuator ranges - type ControllerSpec
    ) -> None:  # return = None - stores the design and packed parameters on self - type None
        self._py.spec = spec
        md = self._py.assembly_mpc_controller_design(spec)
        self.mpc = md
        p = self.params
        self.params_f64 = _packing_mpc(md, p.measurement == "latest", float(spec.heater_dac.code_min),
                                    float(spec.heater_dac.code_max), float(p.lock_pm), int(p.qp_max_iter),
                                    float(p.qp_tol), float(p.code_margin))
        # the one user integer is 1 for the latest-sample measurement and 0 for the block mean.
        self.params_i64 = np.array([1 if p.measurement == "latest" else 0], np.int64)
        super().reset(spec)

    # report state, lock, estimated detuning, disturbance and QP iterations from the packed compiled state.
    # axes - B = worlds, N = rings.
    def telemetry(
        self: CompiledMpc,  # self = controller (mixed units) - compiled bank of finite-horizon heater controllers - type CompiledMpc
    ) -> dict[str, np.ndarray]:  # return = telemetry (mixed units) - estimator and QP arrays keyed by name - type dict[str, np.ndarray], each shape (B, N)
        d = self.mpc.lqg
        _, _, s_i, s_f = self.state
        B = s_f.shape[0]
        N, nz, nu = d.Phi.shape[0], d.helper_state_count, self.mpc.Nu
        # per-ring [z, u, innov, x, yq] state blocks of every world.
        blk = s_f[:, :N * (nz + 2 + 3 * nu)].reshape(B, N, nz + 2 + 3 * nu)
        z = blk[..., :nz]
        # estimated detuning error Cd*z and the lock state of every ring.
        det = np.einsum("nz,bnz->bn", d.Cd, z)
        st = s_i[:, 1:1 + N]
        lock = st == ST_LOCK
        return {"state": st.astype(float), "locked": (lock & (np.abs(det) < self.params.lock_pm)).astype(float),
                "detuning_est_pm": np.where(lock, d.det0_pm[None] + det, np.nan), "integrator": z[..., d.nc],
                "qp_iterations": s_i[:, 1 + N:1 + 2 * N].astype(float)}


assembly_register_controller("mpc_c", CompiledMpc)
