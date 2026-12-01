# Design the observer and regulator for a sampled ring.
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import scipy.linalg as sla

from mrm.control import models as linear_models

ST_INIT = 0          # waiting for the first valid sample
ST_RAMP = 1          # cold start - ramp up to the nominal lock code + margin
ST_PROBE = 2         # cool along the self-locked branch to measure the drop peak
ST_RELOCK = 3        # heat back up to the stable side after the peak (or a fold)
ST_LOCK = 4          # Kalman filter + LQG
ST_FAIL = 5          # the acquisition ran out of heater range
_PM = 1e12           # m -> pm


# Per-ring matrices of the augmented model and its gains (arrays stacked over rings, axis 0 = ring).
# nz = nc + nw states - nc = thermal + delay line (codes), nw = 1 (d) or 2 (d, r).
# Phi (N, nz, nz), Gz (N, nz), Cy (N,nz) maps state to monitor codes, and Cd (N,nz) maps state to pm.
# Lk (N,nz) is the Kalman gain, and Kf (N,nz) gives u_dev=-Kf*z.
# zu and zd (N,nz) are steady states per drive deviation and per disturbance (pm).
# u0, y0, y_zero, y_pk, and det0_pm (N,) define the operating point.
# frac = (y0-y_zero)/(y_pk-y_zero) (1), and sigma_y (N,) is noise in codes.
# regulated (N,) bool - False where the regulator/LQR has no solution (no heater authority at the operating point) -
# such a ring gets Kf = 0.
# models - the LinearModels (Python side only).
@dataclass(frozen=True)
class LqgDesign:
    nc: int
    nw: int
    Phi: np.ndarray
    Gz: np.ndarray
    Cy: np.ndarray
    Cd: np.ndarray
    Lk: np.ndarray
    Kf: np.ndarray
    zu: np.ndarray
    zd: np.ndarray
    u0: np.ndarray
    y0: np.ndarray
    y_zero: np.ndarray
    y_pk: np.ndarray
    det0_pm: np.ndarray
    sigma_y: np.ndarray
    Ts: float
    regulated: np.ndarray | None = None
    models: list = field(default_factory=list, repr=False)

    @property
    def helper_state_count(
        self: LqgDesign,  # self = design (mixed units) - sampled dynamics, observation matrices and feedback gains per ring - type LqgDesign
    ) -> int:
        return self.Phi.shape[1]

    @property
    def helper_target_fraction(
        self: LqgDesign,  # self = design (mixed units) - sampled dynamics, observation matrices and feedback gains per ring - type LqgDesign
    ) -> np.ndarray:
        return (self.y0 - self.y_zero) / (self.y_pk - self.y_zero)


# solve the discrete Riccati equation and return state-feedback gain K for u=-K*x.
def _solver_discrete_lqr_gain(
    A,
    B,
    Q,
    R,
):
    P = sla.solve_discrete_are(A, B, Q, R)
    return np.linalg.solve(R + B.T @ P @ B, B.T @ P @ A)


# delay-augmented model with the disturbance states (d in pm, r in pm/ms) - the delay line has at least `n_delay` entries (a common state size for rings with different delays, e.g. an ADC mux).
def _assembly_augmented_model(
    lm: linear_models.LinearModel,
    ramp: bool,
    n_delay: int | None = None,  # n_delay = minimum history (samples) - optional lower bound on the shift-register length for a common bank layout - type int | None
):
    Pz, Gu, Gd, C, Dd, nd = lm.assembly_delayed_model(n_delay=n_delay)
    nc = Pz.shape[0]
    nw = 2 if ramp else 1
    nz = nc + nw
    Ts_ms = lm.Ts * 1e3
    s_pm = float(lm.Dc[1, 1]) * _PM            # pm of resonance per K of the ring-temperature disturbance
    Gd = Gd / s_pm                              # the d state is in pm of open-loop resonance shift - d_K = d_pm / s
    Dd = Dd / s_pm
    Phi = np.zeros((nz, nz))
    Phi[:nc, :nc] = Pz
    Phi[:nc, nc] = Gd
    Phi[nc, nc] = 1.0
    if ramp:
        Phi[nc, nc + 1] = Ts_ms                # d[k+1] = d[k] + Ts r[k], r in pm/ms
        Phi[nc + 1, nc + 1] = 1.0
    Gz = np.zeros(nz)
    Gz[:nc] = Gu
    Cy = np.zeros(nz)
    Cy[:nc] = C[0]
    Cy[nc] = Dd[0]
    Cd = np.zeros(nz)
    Cd[:nc] = C[1] * _PM
    Cd[nc] = Dd[1] * _PM                        # = 1 (pm per pm)
    return (
        Phi,
        Gz,
        Cy,
        Cd,
        nc,
        nw,
    )


# Francis regulator equations for the exosystem W of (d, r) - returns Pi (nc, nw), Gam (nw,).
def _solver_regulator_equations(
    Phi,
    Gz,
    Cd,
    nc,
    nw,
):
    W = Phi[nc:, nc:]
    Pc = Phi[:nc, :nc]
    E = Phi[:nc, nc:]
    F = Cd[nc:]
    I = np.eye(nc)
    top = np.concatenate([np.kron(W.T, I) - np.kron(np.eye(nw), Pc), -np.kron(np.eye(nw), Gz[:nc, None])], axis=1)
    bot = np.concatenate([np.kron(np.eye(nw), Cd[None, :nc]), np.zeros((nw, nw))], axis=1)
    Mx = np.concatenate([top, bot], axis=0)
    rhs = np.concatenate([E.T.reshape(-1), -F])
    # raises LinAlgError when the equations have no solution - no heater authority at the operating point (a model linearized beyond the code range or in the driver's compliance, dP/dcode = 0) - assembly_lqg_design then marks the ring unregulated
    solution = np.linalg.solve(Mx, rhs)
    if not (np.all(np.isfinite(solution)) and np.allclose(Mx @ solution, rhs, rtol=1e-6,
                                                     atol=1e-9 * max(1.0, float(np.max(np.abs(rhs)))))):
        raise np.linalg.LinAlgError("regulator equations are singular (no heater authority)")
    Pi = solution[:nc * nw].reshape(nw, nc).T
    Gam = solution[nc * nw:]
    return (
        Pi,
        Gam,
    )


# build each ring's augmented estimator and output-regulation gains.
# z contains thermal/delay states plus d and optional rate.
# _assembly_augmented_model converts the additive ring-temperature disturbance to its open-loop resonance shift in pm.
# solve a discrete Riccati equation for prior covariance and use L=P*C_y.T/(C_y*P*C_y.T+R).
# solve Francis regulator equations for the disturbance response Pi/Gam, then LQR for deviations —
# Pi*W = Phi_c*Pi + Gamma_c*Gam + E
# 0 = C_delta*Pi + F
# u_dev = Gam*w - K*(z_c-Pi*w).
# W advances d by Ts_ms*rate when ramp=True.
# LQR weights detuning by 1/q_pm^2 and heater code by 1/r_codes^2.
# pack both pieces into u_dev=-Kf*z.
# unregulated rings receive zero feedback gains.
# q_d_pm and q_rate_pm_per_ms are disturbance/rate random-walk scales per update.
# q_x_pm sets thermal-state process error, divided by its detuning weight.
# all become variances.
# measurement variance combines nominal AFE/quantization noise averaged over samples_per_step with sigma_extra_codes in quadrature.
# these scales are estimator/control hyperparameters, not sampled Truth.
# use a common delay length at least n_delay so matrices stack over rings.
# kalman=False returns zero estimator gains for full-state users, avoiding an unobservable monitor
# at a drop peak or beyond heater authority.
def assembly_lqg_design(
    models: list,
    *,
    q_pm: float = 1.0,
    r_codes: float = 40.0,
    q_d_pm: float = 0.3,
    q_rate_pm_per_ms: float = 2.0,
    q_x_pm: float = 0.01,
    sigma_extra_codes: float = 2.0,
    samples_per_step: float = 2.5,
    ramp: bool = True,
    n_delay: int | None = None,  # n_delay = minimum history (samples) - optional lower bound on the shift-register length for a common bank layout - type int | None
    kalman: bool = True,
) -> LqgDesign:
    matrices = {k: [] for k in ("Phi", "Gz", "Cy", "Cd", "Lk", "Kf", "zu", "zd", "regulated")}
    nc = nw = None
    delay_states = max([linear_model.helper_delay_history_length() for linear_model in models] + [0 if n_delay is None else int(n_delay)])
    for linear_model in models:
        Phi, Gz, Cy, Cd, nc, nw = _assembly_augmented_model(linear_model, ramp, delay_states)
        nz = nc + nw
        nx = linear_model.Ac.shape[0]
        # Kalman (filter form) - prior covariance from the DARE, gain L = P C'(C P C' + R)^-1
        q = np.zeros(nz)
        detuning_weights = np.abs(Cd[:nx])
        detuning_weights = np.where(detuning_weights > 0, detuning_weights,
            np.max(detuning_weights) if np.any(detuning_weights > 0) else 1.0)
        q[:nx] = (q_x_pm / detuning_weights) ** 2
        q[nc] = q_d_pm ** 2
        if ramp:
            q[nc + 1] = q_rate_pm_per_ms ** 2
        measurement_sigma_codes = float(linear_model.op.y_sigma_codes[linear_model.ring])
        R = np.array([[measurement_sigma_codes ** 2 / max(samples_per_step, 1.0) + sigma_extra_codes ** 2]])
        if kalman:
            P = sla.solve_discrete_are(Phi.T, Cy[:, None], np.diag(q), R)
            S = Cy @ P @ Cy + R[0, 0]
            Lk = P @ Cy / S
        else:
            Lk = np.zeros(nz)
        # regulator equations + LQR on the controllable part
        Pc, Gc, Cdc = Phi[:nc, :nc], Gz[:nc, None], Cd[:nc]
        Kf = np.zeros(nz)
        zu = np.zeros(nz)
        zd = np.zeros(nz)
        zd[nc] = 1.0
        try:
            Pi, Gam = _solver_regulator_equations(Phi, Gz, Cd, nc, nw)
            Qc = np.outer(Cdc, Cdc) / q_pm ** 2 + 1e-12 * np.eye(nc)
            K = _solver_discrete_lqr_gain(Pc, Gc, Qc, np.array([[1.0 / r_codes ** 2]]))[0]
            Kf[:nc] = K
            Kf[nc:] = -(Gam + K @ Pi)
            # steady states per unit u_dev and per unit d (pm) - (I - Phi_c) z = Gamma u + E d
            A_ss = np.eye(nc) - Pc
            zu[:nc] = np.linalg.solve(A_ss, Gz[:nc])
            zd[:nc] = np.linalg.solve(A_ss, Phi[:nc, nc])
            ok = bool(np.all(np.isfinite(Kf)) and np.all(np.isfinite(zu)) and np.all(np.isfinite(zd)))
        except (np.linalg.LinAlgError, ValueError):
            # no heater authority at this operating point (beyond the code range, in the driver's compliance) or an operating point that is not open-loop stable - no regulator for this ring (Kf = 0)
            ok = False
        if not ok:
            Kf[:] = 0.0
            zu[:] = 0.0
            zd[:nc] = 0.0
        matrices["regulated"].append(ok)
        for k, v in (("Phi", Phi), ("Gz", Gz), ("Cy", Cy), ("Cd", Cd), ("Lk", Lk), ("Kf", Kf), ("zu", zu),
                     ("zd", zd)):
            matrices[k].append(v)
    static_state = models[0].op
    ring_indices = [linear_model.ring for linear_model in models]
    regulated = np.array(matrices.pop("regulated"), bool)
    return LqgDesign(nc=nc, nw=nw, **{k: np.ascontiguousarray(np.stack(v)) for k, v in matrices.items()},
                     regulated=regulated,
                     u0=np.array([linear_model.helper_equilibrium_heater_code for linear_model in models]),
                         y0=np.array([linear_model.helper_equilibrium_monitor_code for linear_model in models]),
                     y_zero=np.asarray(static_state.y_zero_code, float)[ring_indices],
                         y_pk=np.asarray(static_state.y_peak_code, float)[ring_indices],
                     det0_pm=np.array([linear_model.helper_equilibrium_detuning_m * _PM for linear_model in models]),
                     sigma_y=np.asarray(static_state.y_sigma_codes, float)[ring_indices], Ts=models[0].Ts,
                         models=list(models))


# spectral radius of the LQG (designed on the nominal model) in closed loop with another linear plant (e.g. the linearization of a sampled world, or the nominal one scaled by `gain` at its input).
# < 1 = stable.
# Controller - prior zp, posterior z = zp + L (y - C_y zp), u = -K z, zp+ = Phi z + Gamma u.
# Plant - its own delayed
# model (thermal + delay line) driven by u, y = C_y,plant z_p.
def physics_closed_loop_spectral_radius(
    design: LqgDesign,
    ring: int,
    plant: linear_models.LinearModel,
    gain: float = 1.0,
) -> float:
    Phi, Gz, Cy, Lk, Kf = (design.Phi[ring], design.Gz[ring], design.Cy[ring], design.Lk[ring], design.Kf[ring])
    Pp, Gp, _, Cp, _, _ = plant.assembly_delayed_model()
    Cpy = Cp[0]
    np_, nz = Pp.shape[0], Phi.shape[0]
    I = np.eye(nz)
    Mz = I - np.outer(Lk, Cy)                    # z = Mz zp + L Cpy zt
    Acl = np.zeros((np_ + nz, np_ + nz))
    # u = -Kf (Mz zp + L Cpy zt)
    ku_t = -gain * (Kf @ np.outer(Lk, Cpy))      # u contribution from zt (scaled at the plant input)
    ku_p = -gain * (Kf @ Mz)
    Acl[:np_, :np_] = Pp + np.outer(Gp, ku_t)
    Acl[:np_, np_:] = np.outer(Gp, ku_p)
    G2 = Phi - np.outer(Gz, Kf)
    Acl[np_:, :np_] = G2 @ np.outer(Lk, Cpy)
    Acl[np_:, np_:] = G2 @ Mz
    return float(np.max(np.abs(np.linalg.eigvals(Acl))))
