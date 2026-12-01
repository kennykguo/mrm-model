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

    # number of augmented states nz per ring.
    @property
    def helper_state_count(
        self: LqgDesign,  # self = design (mixed units) - sampled dynamics, observation matrices and feedback gains per ring - type LqgDesign
    ) -> int:  # return = nz (1) - augmented states per ring - type int
        return self.Phi.shape[1]

    # target fraction of each ring's net nominal peak at the operating point.
    # axes - N = rings.
    @property
    def helper_target_fraction(
        self: LqgDesign,  # self = design (mixed units) - sampled dynamics, observation matrices and feedback gains per ring - type LqgDesign
    ) -> np.ndarray:  # return = frac (1) - (y0 - y_zero)/(y_pk - y_zero) of each ring - type float64 ndarray, shape (N,)
        # frac = (y0 - y_zero)/(y_pk - y_zero).
        return (self.y0 - self.y_zero) / (self.y_pk - self.y_zero)


# solve the discrete Riccati equation and return state-feedback gain K for u=-K*x.
# axes - X = states, U = inputs.
def _solver_discrete_lqr_gain(
    A: np.ndarray,  # A = A (1) - state transition matrix - type float64 ndarray, shape (X, X)
    B: np.ndarray,  # B = B (state units per input unit) - input matrix - type float64 ndarray, shape (X, U)
    Q: np.ndarray,  # Q = Q (1/state units^2) - state weight - type float64 ndarray, shape (X, X)
    R: np.ndarray,  # R = R (1/input units^2) - input weight - type float64 ndarray, shape (U, U)
) -> np.ndarray:  # return = K (input units per state unit) - state-feedback gain for u = -K*x - type float64 ndarray, shape (U, X)
    P = sla.solve_discrete_are(A, B, Q, R)
    # K = (R + B'PB)^-1 B'PA from the Riccati solution P.
    return np.linalg.solve(R + B.T @ P @ B, B.T @ P @ A)


# delay-augmented model with the disturbance states (d in pm, r in pm/ms) - the delay line has at least `n_delay` entries (a common state size for rings with different delays, e.g. an ADC mux).
# axes - Z = augmented states.
def _assembly_augmented_model(
    lm: linear_models.LinearModel,  # lm = model (mixed units) - one ring's linear model at the nominal operating point - type LinearModel
    ramp: bool,  # ramp = ramp (1) - include the disturbance rate state r - type bool
    n_delay: int | None = None,  # n_delay = minimum history (samples) - optional lower bound on the shift-register length for a common bank layout - type int | None
) -> tuple[
    np.ndarray,  # return[0] = Phi (1) - augmented state transition - type float64 ndarray, shape (Z, Z)
    np.ndarray,  # return[1] = Gz (states per code) - heater-code input vector - type float64 ndarray, shape (Z,)
    np.ndarray,  # return[2] = Cy (ADC codes per state) - monitor output row - type float64 ndarray, shape (Z,)
    np.ndarray,  # return[3] = Cd (pm per state) - detuning output row - type float64 ndarray, shape (Z,)
    int,  # return[4] = nc (1) - thermal and delay-line states - type int
    int,  # return[5] = nw (1) - disturbance states, 1 for d or 2 for d and r - type int
]:
    Pz, Gu, Gd, C, Dd, nd = lm.assembly_delayed_model(n_delay=n_delay)
    nc = Pz.shape[0]
    # nw = 2 disturbance states (d, r) with ramp, otherwise 1 (d), and nz = nc + nw.
    nw = 2 if ramp else 1
    nz = nc + nw
    Ts_ms = lm.Ts * 1e3
    s_pm = float(lm.Dc[1, 1]) * _PM            # pm of resonance per K of the ring-temperature disturbance
    Gd = Gd / s_pm                              # the d state is in pm of open-loop resonance shift - d_K = d_pm / s
    Dd = Dd / s_pm
    # thermal block Pz, disturbance coupling Gd, and d held constant between steps.
    Phi = np.zeros((nz, nz))
    Phi[:nc, :nc] = Pz
    Phi[:nc, nc] = Gd
    Phi[nc, nc] = 1.0
    # with ramp, d integrates the rate r, which is held constant.
    if ramp:
        Phi[nc, nc + 1] = Ts_ms                # d[k+1] = d[k] + Ts r[k], r in pm/ms
        Phi[nc + 1, nc + 1] = 1.0
    # the heater input drives the thermal states, and the monitor row reads them plus d.
    Gz = np.zeros(nz)
    Gz[:nc] = Gu
    Cy = np.zeros(nz)
    Cy[:nc] = C[0]
    Cy[nc] = Dd[0]
    # the detuning row Cd is in pm.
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
# axes - Z = augmented states, C = thermal and delay-line states, W = disturbance states.
def _solver_regulator_equations(
    Phi: np.ndarray,  # Phi = Phi (1) - augmented state transition - type float64 ndarray, shape (Z, Z)
    Gz: np.ndarray,  # Gz = Gz (states per code) - heater-code input vector - type float64 ndarray, shape (Z,)
    Cd: np.ndarray,  # Cd = Cd (pm per state) - detuning output row - type float64 ndarray, shape (Z,)
    nc: int,  # nc = C (1) - thermal and delay-line states - type int
    nw: int,  # nw = W (1) - disturbance states - type int
) -> tuple[
    np.ndarray,  # return[0] = Pi (states per disturbance unit) - steady thermal state per disturbance state - type float64 ndarray, shape (C, W)
    np.ndarray,  # return[1] = Gam (codes per disturbance unit) - steady heater deviation per disturbance state - type float64 ndarray, shape (W,)
]:
    # W is the exosystem block, Pc the thermal block, E the disturbance coupling and F the direct detuning of d and r.
    W = Phi[nc:, nc:]
    Pc = Phi[:nc, :nc]
    E = Phi[:nc, nc:]
    F = Cd[nc:]
    I = np.eye(nc)
    # Pi*W = Phi_c*Pi + Gamma_c*Gam + E in Kronecker form on vec(Pi) and Gam.
    top = np.concatenate([np.kron(W.T, I) - np.kron(np.eye(nw), Pc), -np.kron(np.eye(nw), Gz[:nc, None])], axis=1)
    # 0 = C_delta*Pi + F in Kronecker form.
    bot = np.concatenate([np.kron(np.eye(nw), Cd[None, :nc]), np.zeros((nw, nw))], axis=1)
    Mx = np.concatenate([top, bot], axis=0)
    rhs = np.concatenate([E.T.reshape(-1), -F])
    # raises LinAlgError when the equations have no solution - no heater authority at the operating point (a model linearized beyond the code range or in the driver's compliance, dP/dcode = 0) - assembly_lqg_design then marks the ring unregulated
    solution = np.linalg.solve(Mx, rhs)
    # a non-finite or inaccurate solution also means the equations are singular.
    if not (np.all(np.isfinite(solution)) and np.allclose(Mx @ solution, rhs, rtol=1e-6,
                                                     atol=1e-9 * max(1.0, float(np.max(np.abs(rhs)))))):
        raise np.linalg.LinAlgError("regulator equations are singular (no heater authority)")
    # unpack column-major vec(Pi) into (nc, nw), followed by Gam.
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
    models: list,  # models = models (mixed units) - one LinearModel per ring at the nominal operating point - type list of LinearModel
    *,
    q_pm: float = 1.0,  # q_pm = q (pm) - LQR detuning error scale - type float
    r_codes: float = 40.0,  # r_codes = r (codes) - LQR heater move scale - type float
    q_d_pm: float = 0.3,  # q_d_pm = q_d (pm) - disturbance random walk per update - type float
    q_rate_pm_per_ms: float = 2.0,  # q_rate_pm_per_ms = q_r (pm/ms) - disturbance-rate random walk per update - type float
    q_x_pm: float = 0.01,  # q_x_pm = q_x (pm) - thermal-state model error per update, as the detuning it causes - type float
    sigma_extra_codes: float = 2.0,  # sigma_extra_codes = sigma_extra (ADC codes) - unmodelled measurement error added in quadrature - type float
    samples_per_step: float = 2.5,  # samples_per_step = n_s (samples) - monitor samples averaged per update - type float
    ramp: bool = True,  # ramp = ramp (1) - include the disturbance rate state r - type bool
    n_delay: int | None = None,  # n_delay = minimum history (samples) - optional lower bound on the shift-register length for a common bank layout - type int | None
    kalman: bool = True,  # kalman = kalman (1) - design the Kalman gain, or return zero estimator gains when False - type bool
) -> LqgDesign:  # return = design (mixed units) - per-ring matrices and gains stacked over rings - type LqgDesign
    matrices = {k: [] for k in ("Phi", "Gz", "Cy", "Cd", "Lk", "Kf", "zu", "zd", "regulated")}
    nc = nw = None
    # common delay-line length - the longest ring history, and at least n_delay when given.
    delay_states = max([linear_model.helper_delay_history_length() for linear_model in models] + [0 if n_delay is None else int(n_delay)])
    # design each ring separately, then stack the matrices.
    for linear_model in models:
        # nz = nc + nw augmented states, the first nx of them thermal.
        Phi, Gz, Cy, Cd, nc, nw = _assembly_augmented_model(linear_model, ramp, delay_states)
        nz = nc + nw
        nx = linear_model.Ac.shape[0]
        # Kalman (filter form) - prior covariance from the DARE, gain L = P C'(C P C' + R)^-1
        q = np.zeros(nz)
        detuning_weights = np.abs(Cd[:nx])
        # a thermal state with zero detuning weight takes the largest nonzero weight, or one when all are zero.
        detuning_weights = np.where(detuning_weights > 0, detuning_weights,
            np.max(detuning_weights) if np.any(detuning_weights > 0) else 1.0)
        # process variances - (q_x_pm/weight)^2 for thermal states and q_d_pm^2 for d.
        q[:nx] = (q_x_pm / detuning_weights) ** 2
        q[nc] = q_d_pm ** 2
        # with ramp, the rate state also needs a process variance.
        if ramp:
            # the rate state has variance q_rate_pm_per_ms^2.
            q[nc + 1] = q_rate_pm_per_ms ** 2
        # measurement variance - nominal noise averaged over samples_per_step plus sigma_extra_codes^2.
        measurement_sigma_codes = float(linear_model.op.y_sigma_codes[linear_model.ring])
        R = np.array([[measurement_sigma_codes ** 2 / max(samples_per_step, 1.0) + sigma_extra_codes ** 2]])
        # kalman=False returns zero estimator gains for full-state users.
        if kalman:
            P = sla.solve_discrete_are(Phi.T, Cy[:, None], np.diag(q), R)
            # S = Cy P Cy' + R and L = P Cy'/S.
            S = Cy @ P @ Cy + R[0, 0]
            Lk = P @ Cy / S
        else:
            # no estimator gain without the Kalman design.
            Lk = np.zeros(nz)
        # regulator equations + LQR on the controllable part
        Pc, Gc, Cdc = Phi[:nc, :nc], Gz[:nc, None], Cd[:nc]
        Kf = np.zeros(nz)
        zu = np.zeros(nz)
        zd = np.zeros(nz)
        zd[nc] = 1.0
        # a ring without heater authority, or with an operating point that is not open-loop stable, raises here.
        try:
            Pi, Gam = _solver_regulator_equations(Phi, Gz, Cd, nc, nw)
            # LQR weights detuning by 1/q_pm^2 and heater code by 1/r_codes^2.
            Qc = np.outer(Cdc, Cdc) / q_pm ** 2 + 1e-12 * np.eye(nc)
            K = _solver_discrete_lqr_gain(Pc, Gc, Qc, np.array([[1.0 / r_codes ** 2]]))[0]
            # pack u_dev = Gam*w - K*(z_c - Pi*w) into u_dev = -Kf*z.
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
        # unregulated rings receive zero feedback gains and steady states.
        if not ok:
            Kf[:] = 0.0
            zu[:] = 0.0
            zd[:nc] = 0.0
        matrices["regulated"].append(ok)
        # add this ring's matrices to the bank lists.
        for k, v in (("Phi", Phi), ("Gz", Gz), ("Cy", Cy), ("Cd", Cd), ("Lk", Lk), ("Kf", Kf), ("zu", zu),
                     ("zd", zd)):
            matrices[k].append(v)
    # stack the matrices and read the operating point from the linear models and the shared nominal state.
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
    design: LqgDesign,  # design = design (mixed units) - nominal LQG matrices and gains - type LqgDesign
    ring: int,  # ring = n (1) - ring index of the design to test - type int
    plant: linear_models.LinearModel,  # plant = plant (mixed units) - linear model driven by the controller - type LinearModel
    gain: float = 1.0,  # gain = g (1) - scale applied to the command at the plant input - type float
) -> float:  # return = rho (1) - largest closed-loop eigenvalue magnitude, below 1 when stable - type float
    Phi, Gz, Cy, Lk, Kf = (design.Phi[ring], design.Gz[ring], design.Cy[ring], design.Lk[ring], design.Kf[ring])
    Pp, Gp, _, Cp, _, _ = plant.assembly_delayed_model()
    Cpy = Cp[0]
    np_, nz = Pp.shape[0], Phi.shape[0]
    # I is the nz-by-nz identity.
    I = np.eye(nz)
    Mz = I - np.outer(Lk, Cy)                    # z = Mz zp + L Cpy zt
    # closed-loop matrix over the stacked state [zt plant, zp controller prior].
    Acl = np.zeros((np_ + nz, np_ + nz))
    # u = -Kf (Mz zp + L Cpy zt)
    ku_t = -gain * (Kf @ np.outer(Lk, Cpy))      # u contribution from zt (scaled at the plant input)
    # u contribution from zp, scaled at the plant input.
    ku_p = -gain * (Kf @ Mz)
    # plant rows - zt+ = Pp zt + Gp u.
    Acl[:np_, :np_] = Pp + np.outer(Gp, ku_t)
    Acl[:np_, np_:] = np.outer(Gp, ku_p)
    # controller rows - zp+ = Phi z + Gz u with u = -Kf z, so zp+ = (Phi - Gz Kf) z.
    G2 = Phi - np.outer(Gz, Kf)
    # zp+ from zt through the posterior correction L Cpy.
    Acl[np_:, :np_] = G2 @ np.outer(Lk, Cpy)
    # zp+ from zp through Mz.
    Acl[np_:, np_:] = G2 @ Mz
    # spectral radius - the largest eigenvalue magnitude.
    return float(np.max(np.abs(np.linalg.eigvals(Acl))))
