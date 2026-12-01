# build the nominal MPC prediction and QP matrices, its unconstrained gain and closed-loop spectral radius.
# U contains future heater-code deviations from nominal u0, not increments.
# predict detuning delta_j=F_j*z+H_j*U.
# penalize detuning error and successive command differences —
# sum((delta_j/q_pm)^2) + sum(((U_i-U_(i-1))/r_codes)^2).
# constrain absolute codes and each command change.
# U_(-1) is the previous command deviation.
# Nu decisions remain free, then hold the last one through prediction horizon Np.
# finite move blocking leaves a small ramp error — about 0.005 pm for a 20 pm/ms nominal ramp, while step error vanishes.
# this differs from LQG's exact nominal ramp regulation.
# LinearMPC and CompiledMpc in mrm/control/baselines/mpc.py use this design.
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from mrm.control import models as linear_models
from mrm.control.baselines.lqg.design import LqgDesign

__all__ = ["MpcDesign", "assembly_mpc_design", "helper_mpc_equivalent_gain"]


# Per-ring MPC matrices (axis 0 = ring).
# F (N, Np, nz) pm per state, H (N, Np, Nu) pm per code, P (N, Nu, Nu)
# Fq (N,Nu,nz) and gprev (N,Nu) give q=Fq*z+gprev*u_prev.
# Minv (N,Nu,Nu) is the ADMM matrix.
# a (2*Nu,Nu) stacks I above D, with rho (N,), sigma, and alpha.
# lqg - the estimator design.
@dataclass(frozen=True)
class MpcDesign:
    lqg: LqgDesign
    Np: int
    Nu: int
    F: np.ndarray
    H: np.ndarray
    P: np.ndarray
    Fq: np.ndarray
    gprev: np.ndarray
    Minv: np.ndarray
    A: np.ndarray
    rho: np.ndarray
    sigma: float
    alpha: float
    slew: float
    extra: dict = field(default_factory=dict)


# first-difference matrix D, so (D*U)_i = U_i - U_(i-1) with U_(-1) left out.
def _assembly_difference_matrix(
    nu: int,  # nu = Nu (1) - number of free moves - type int
) -> np.ndarray:  # return = D (1) - identity minus the subdiagonal identity - type float64 ndarray, shape (nu, nu)
    D = np.eye(nu)
    # subtract 1 on the subdiagonal so row i takes U_i - U_(i-1).
    D[1:, :-1] -= np.eye(nu - 1)
    return D


# build per-ring finite-horizon predictions and a constrained QP.
# require Np>=Nu>=1.
# F propagates the current estimator state.
# H accumulates effects of future command deviations, holding the last free command after Nu.
# penalize detuning with 1/q_pm^2 and differences with 1/r_codes^2.
# a stacks identity and first differences, so boxes on A*U express code and slew bounds.
# precompute (P+sigma*I+rho*A.T*A)^-1 per ring.
# rho scales with mean diagonal P.
# q_pm, r_codes, rho_scale, sigma, alpha, horizons, and slew are design hyperparameters.
def assembly_mpc_design(
    lqg: LqgDesign,  # lqg = design (mixed units) - nominal LQG matrices and gains, whose estimator the MPC reuses - type LqgDesign
    *,
    Np: int = 20,  # Np = Np (steps) - prediction horizon - type int
    Nu: int = 4,  # Nu = Nu (1) - free moves before the last one is held (move blocking) - type int
    q_pm: float = 1.0,  # q_pm = q (pm) - detuning error scale of the cost - type float
    r_codes: float = 40.0,  # r_codes = r (codes) - move penalty scale of the cost - type float
    slew_codes: float = 500.0,  # slew_codes = slew (codes per step) - design slew limit - type float
    rho_scale: float = 0.1,  # rho_scale = rho_scale (1) - ADMM rho = rho_scale x mean(diag(P)) - type float
    sigma: float = 1e-9,  # sigma = sigma (same units as P) - ADMM sigma added to the diagonal of P - type float
    alpha: float = 1.6,  # alpha = alpha (1) - ADMM relaxation - type float
) -> MpcDesign:  # return = design (mixed units) - per-ring prediction, cost and ADMM matrices with the LQG estimator - type MpcDesign
    # require Np>=Nu>=1.
    if not (Np >= Nu >= 1):
        raise ValueError(f"need Np >= Nu >= 1, got Np={Np}, Nu={Nu}")
    N, nz = lqg.Phi.shape[0], lqg.helper_state_count
    # a stacks identity and first differences, so boxes on A*U express code and slew bounds.
    D = _assembly_difference_matrix(Nu)
    A = np.concatenate([np.eye(Nu), D], axis=0)
    # per-ring prediction, cost and ADMM arrays (axis 0 = ring).
    F = np.zeros((N, Np, nz))
    H = np.zeros((N, Np, Nu))
    P = np.zeros((N, Nu, Nu))
    Fq = np.zeros((N, Nu, nz))
    gprev = np.zeros((N, Nu))
    Minv = np.zeros((N, Nu, Nu))
    # rho per ring, and e1 selects the first difference U_0 - U_(-1), where U_(-1) is the previous command deviation.
    rho = np.zeros(N)
    e1 = np.zeros(Nu)
    e1[0] = 1.0
    # penalize detuning with 1/q_pm^2 and differences with 1/r_codes^2.
    wq = 1.0 / q_pm ** 2
    wr = 1.0 / r_codes ** 2
    # each ring has its own prediction and QP matrices.
    for n in range(N):
        Phi, Gz, Cd = lqg.Phi[n], lqg.Gz[n], lqg.Cd[n]
        # free response - delta_j = Cd Phi^j z0 (F), forced response H (below)
        zfree = np.eye(nz)
        # F propagates the current estimator state.
        for j in range(1, Np + 1):
            # advance Phi^j by one step and map it to detuning row j.
            zfree = Phi @ zfree
            F[n, j - 1] = Cd @ zfree
        # z_j = Phi^j z0 + sum_{i<j} Phi^{j-1-i} Gz u_i - u_i = U[min(i, Nu-1)]
        powers = [np.eye(nz)]
        # powers[k] = Phi^k for k = 0..Np.
        for _ in range(Np):
            # the next power is Phi times the last one.
            powers.append(Phi @ powers[-1])
        # H accumulates effects of future command deviations, holding the last free command after Nu.
        for j in range(1, Np + 1):
            # each earlier command i contributes to the detuning at step j.
            for i in range(j):
                # commands after Nu - 1 reuse the last free move.
                col = min(i, Nu - 1)
                H[n, j - 1, col] += Cd @ powers[j - 1 - i] @ Gz
        # P = 2*(wq*H.T*H + wr*D.T*D), symmetrized.
        Pn = 2.0 * (wq * H[n].T @ H[n] + wr * D.T @ D)
        P[n] = 0.5 * (Pn + Pn.T)
        # Fq and gprev give q=Fq*z+gprev*u_prev.
        Fq[n] = 2.0 * wq * H[n].T @ F[n]
        gprev[n] = -2.0 * wr * D.T @ e1
        # rho scales with mean diagonal P.
        rho[n] = rho_scale * float(np.mean(np.diag(P[n])))
        # precompute (P+sigma*I+rho*A.T*A)^-1 per ring.
        Minv[n] = np.linalg.inv(P[n] + sigma * np.eye(Nu) + rho[n] * A.T @ A)
    return MpcDesign(lqg=lqg, Np=int(Np), Nu=int(Nu), F=F, H=H, P=P, Fq=Fq, gprev=gprev, Minv=Minv, A=A, rho=rho,
                     sigma=float(sigma), alpha=float(alpha), slew=float(slew_codes))


# the unconstrained MPC as a linear law U0 = -k_z z - k_p u_prev (first row of -P^-1 [Fq, gprev]).
# axes - Z = augmented estimator states.
def helper_mpc_equivalent_gain(
    md: MpcDesign,  # md = design (mixed units) - MPC prediction and cost matrices - type MpcDesign
    ring: int,  # ring = n (1) - ring index of the design - type int
) -> tuple[
    np.ndarray,  # return[0] = k_z (codes per state) - feedback row on the estimator state z - type float64 ndarray, shape (Z,)
    float,  # return[1] = k_p (1) - feedback on the previous command deviation u_prev - type float
]:
    # first row of -P^-1 [Fq, gprev] gives U0 = -k_z z - k_p u_prev.
    Pinv = np.linalg.inv(md.P[ring])
    kz = (Pinv @ md.Fq[ring])[0]
    kp = (Pinv @ md.gprev[ring])[0]
    return (
        kz,
        kp,
    )


# spectral radius of the unconstrained MPC + Kalman filter (nominal design) with another linear plant.
def physics_mpc_closed_loop_spectral_radius(
    md: MpcDesign,  # md = design (mixed units) - nominal MPC and LQG estimator matrices - type MpcDesign
    ring: int,  # ring = n (1) - ring index of the design to test - type int
    plant: linear_models.LinearModel,  # plant = plant (mixed units) - linear model driven by the controller - type LinearModel
    gain: float = 1.0,  # gain = g (1) - scale applied to the command at the plant input - type float
) -> float:  # return = rho (1) - largest closed-loop eigenvalue magnitude, below 1 when stable - type float
    # d is the nominal LQG estimator design, and kz, kp the unconstrained MPC feedback U0 = -kz*z - kp*u_prev.
    d = md.lqg
    Phi, Gz, Cy, Lk = d.Phi[ring], d.Gz[ring], d.Cy[ring], d.Lk[ring]
    kz, kp = helper_mpc_equivalent_gain(md, ring)
    Pp, Gp, _, Cp, _, _ = plant.assembly_delayed_model()
    Cpy = Cp[0]
    npl, nz = Pp.shape[0], Phi.shape[0]
    # Mz = I - L*C_y, so the posterior is z = Mz*zp + L*Cpy*zt.
    Mz = np.eye(nz) - np.outer(Lk, Cy)
    # the state stacks zt, zp, and u_prev.
    # z=Mz*zp+L*Cpy*zt, and u=-kz*z-kp*u_prev.
    n_all = npl + nz + 1
    Acl = np.zeros((n_all, n_all))
    # u contribution from zt.
    uz_t = -kz @ np.outer(Lk, Cpy)
    # u contribution from zp.
    uz_p = -kz @ Mz
    up = -kp
    # plant rows - zt+ = Pp*zt + Gp*g*u.
    Acl[:npl, :npl] = Pp + gain * np.outer(Gp, uz_t)
    # plant input from zp, scaled at the plant input.
    Acl[:npl, npl:npl + nz] = gain * np.outer(Gp, uz_p)
    # plant input from u_prev, scaled at the plant input.
    Acl[:npl, -1] = gain * Gp * up
    # controller rows - zp+ = Phi*z + Gz*u, from zt through the posterior correction L*Cpy.
    Acl[npl:npl + nz, :npl] = Phi @ np.outer(Lk, Cpy) + np.outer(Gz, uz_t)
    # zp+ from zp through Mz.
    Acl[npl:npl + nz, npl:npl + nz] = Phi @ Mz + np.outer(Gz, uz_p)
    # zp+ from u_prev through the command.
    Acl[npl:npl + nz, -1] = Gz * up
    # the last row stores u as the next u_prev.
    Acl[-1, :npl] = uz_t
    Acl[-1, npl:npl + nz] = uz_p
    Acl[-1, -1] = up
    # spectral radius - the largest eigenvalue magnitude.
    return float(np.max(np.abs(np.linalg.eigvals(Acl))))
