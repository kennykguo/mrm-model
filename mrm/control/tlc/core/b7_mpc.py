# Vendored from msilve160/ECE496_project@ae9556b, thermal_control/tlc/b7_mpc.py (Apache-2.0, see LICENSE).
# Changes from the source are listed in mrm/control/tlc/core/README.md.
"""B7 Linear MPC solved by the fast gradient method."""
from __future__ import annotations

import numpy as np

from .params import ControllerParams
from .b4_thermal_model import ThermalModel


class B7MPC:
    # set the horizon size and an empty warm start and matrix cache.
    def __init__(
        self: B7MPC,  # self = MPC (mixed units) - condensed prediction matrices, warm start and step-matrix cache - type B7MPC
        cp: ControllerParams,  # cp = settings (mixed units) - controller settings supplying ring count, horizon and weights - type ControllerParams
    ) -> None:  # return = None - the MPC is initialized in place - type None
        self.N = cp.n_rings
        self.cp = cp
        self.nh = cp.horizon
        # the decision vector holds one command per ring per horizon step.
        self.nv = self.N * self.nh
        self.U = None
        self.iters_used = 0
        self._cache = {}

    # condensed prediction matrices: h_pred = free(z) + G U  (U ordered step-major).
    def assembly_prediction_matrices(
        self: B7MPC,  # self = MPC (mixed units) - condensed prediction matrices, warm start and step-matrix cache - type B7MPC
        model: ThermalModel,  # model = thermal model (mixed units) - fast, slow-self and crosstalk heater gains with their per-step decays - type ThermalModel
    ) -> None:  # return = None - G, the decay powers, the difference matrix D and the model are stored, and the cache is cleared - type None
        nh = self.nh
        # G is square with N * nh rows and columns, one per ring per horizon step.
        G = np.zeros((self.N * nh, self.N * nh))
        # block (j, i) is the detuning at step j+1 per unit command applied at step i+1.
        for j in range(nh):          # prediction step j+1
            for i in range(j + 1):   # input applied at step i+1
                blk = np.zeros((self.N, self.N))
                # the fast self gain acts only in the step its command is applied.
                if i == j:
                    blk += np.diag(model.gf)
                # slow self and crosstalk paths are first-order lags decayed by a^(j - i).
                blk += (model.a_hs ** (j - i)) * (1 - model.a_hs) * np.diag(model.ghs)
                blk += (model.a_x ** (j - i)) * (1 - model.a_x) * model.gx
                G[j * self.N:(j + 1) * self.N, i * self.N:(i + 1) * self.N] = blk
        self.G = G
        # decay of the present lag states over horizon steps 1..nh.
        self.pw_hs = model.a_hs ** np.arange(1, nh + 1)
        self.pw_x = model.a_x ** np.arange(1, nh + 1)
        # D maps the stacked commands to step-to-step command changes.
        D = np.eye(self.N * nh) - np.eye(self.N * nh, k=-self.N)
        self.D = D
        self.DtD = D.T @ D
        self.model = model
        self._cache = {}

    # axes - N = rings, H = horizon steps.
    # minimise tracking, effort and move costs over the horizon with box bounds by the fast gradient method.
    def solver_heater_commands(
        self: B7MPC,  # self = MPC (mixed units) - condensed prediction matrices, warm start and step-matrix cache - type B7MPC
        delta_hat: np.ndarray,  # delta_hat = delta_hat (GHz) - estimated resonance detuning of each ring, shape (N,) - type float ndarray
        rate_hat: np.ndarray,  # rate_hat = r_hat (GHz/s) - estimated disturbance drift rate of each ring, shape (N,) - type float ndarray
        h_now: np.ndarray,  # h_now = h (GHz) - modelled heater contribution to each ring's detuning now, shape (N,) - type float ndarray
        u_prev: np.ndarray,  # u_prev = u_0 (1) - heater command applied in the last step, fraction of full scale, shape (N,) - type float ndarray
        target: np.ndarray,  # target = delta_ref (GHz) - setpoint detuning of each ring, shape (N,) - type float ndarray
        qmask: np.ndarray,  # qmask = q (1) - tracking weight mask, 1.0 for tracking rings and 0.0 otherwise, shape (N,) - type float ndarray
        lo: np.ndarray,  # lo = u_min (1) - lower command bound of each ring, fraction of full scale, shape (N,) - type float ndarray
        hi: np.ndarray,  # hi = u_max (1) - upper command bound of each ring, fraction of full scale, shape (N,) - type float ndarray
    ) -> tuple[
        np.ndarray,  # return[0] = u (1) - first-step heater command of each ring, fraction of full scale, shape (N,) - type float ndarray
        np.ndarray,  # return[1] = pred (GHz) - predicted detuning of each ring over the horizon, shape (H, N) - type float ndarray
    ]:
        cp = self.cp
        m = self.model
        nh = self.nh
        # free response of the thermal model + estimated drift extrapolation (feedforward)
        free = (self.pw_hs[:, None] * m.z_hs[None, :] + self.pw_x[:, None] * m.z_x[None, :]).ravel()
        decay = cp.rate_decay ** np.arange(1, nh + 1)
        drift = (np.cumsum(decay)[:, None] * rate_hat[None, :] * cp.ts).ravel()
        # c is the predicted detuning with zero new command - disturbance (delta_hat - h_now) plus free response and drift.
        c = np.tile(delta_hat - h_now, nh) + free + drift
        tgt = np.tile(target, nh)
        qv = np.tile(qmask * cp.q_weight, nh)
        G = self.G
        key = tuple(qmask)
        # the Hessian and step constants depend only on which rings track, so reuse them per mask.
        if key not in self._cache:
            # M is the quadratic cost Hessian - tracking G^T Q G, effort r*I and move s*D^T D.
            M = G.T @ (qv[:, None] * G) + cp.r_weight * np.eye(self.nv) + cp.s_weight * self.DtD
            ev = np.linalg.eigvalsh(M)
            # L bounds the gradient Lipschitz constant - 2*lambda_max(M) plus the slew penalty with ||D||^2 <= 4.
            L = 2 * (ev[-1] + cp.slew_penalty * 4)
            # strong convexity over the free variables (fixed rings are pinned by their bounds)
            free = np.tile(qmask > 0, nh)
            # mu is twice the smallest Hessian eigenvalue over free variables, or over all when none track.
            mu = 2 * (np.linalg.eigvalsh(M[np.ix_(free, free)])[0] if free.any() else ev[0])
            # beta is the constant Nesterov momentum (sqrt(L) - sqrt(mu)) / (sqrt(L) + sqrt(mu)).
            beta = (np.sqrt(L) - np.sqrt(mu)) / (np.sqrt(L) + np.sqrt(mu))
            self._cache[key] = (M, L, beta)
        M, L, beta = self._cache[key]
        # b carries the last command into the first move difference; q is the linear cost term.
        b = np.zeros(self.nv); b[:self.N] = u_prev
        q = G.T @ (qv * (c - tgt)) - cp.s_weight * (self.D.T @ b)
        lo_v, hi_v = np.tile(lo, nh), np.tile(hi, nh)
        # with no previous plan, hold the last command over the whole horizon.
        if self.U is None:
            U = np.tile(u_prev, nh)
        else:
            # warm start - shift the previous plan one step and repeat its final step.
            U = np.r_[self.U[self.N:], self.U[-self.N:]]
        U = np.clip(U, lo_v, hi_v)
        y_prev = U.copy()
        z = U.copy()
        dmax = cp.slew_per_step
        # fixed-count projected fast gradient iterations.
        for _ in range(cp.fgm_iters):
            # exc is the part of each command move beyond the slew limit dmax.
            du = self.D @ z - b
            exc = np.sign(du) * np.maximum(np.abs(du) - dmax, 0)
            # gradient of the quadratic cost plus the slew penalty on exc.
            grad = 2 * (M @ z + q) + 2 * cp.slew_penalty * (self.D.T @ exc)
            # projected gradient step onto the bounds, then momentum extrapolation.
            y = np.clip(z - grad / L, lo_v, hi_v)
            z = y + beta * (y - y_prev)
            y_prev = y
        self.U = y_prev
        self.iters_used = cp.fgm_iters
        # predicted detuning with the chosen plan.
        pred = c + G @ self.U
        return (
            self.U[:self.N].copy(),
            pred.reshape(nh, self.N),
        )
