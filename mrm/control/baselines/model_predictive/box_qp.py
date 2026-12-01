# solve the box-constrained quadratic programs of the MPC.
# solver_admm_box_qp solves per-ring problems with independent stopping.
# the solver uses the OSQP-style ADMM form, Stellato et al., Math.
# Prog.
# Comp. 12, 637, 2020, section 3.
# verification compares random constrained problems with scipy trust-constr and KKT conditions.
from __future__ import annotations

import numpy as np

__all__ = ["solver_admm_box_qp"]


# solve min 0.5*x.T*P*x+q.T*x with lo<=A*x<=hi over leading batch axes.
# x is the decision vector.
# z is its projected A*x auxiliary, distinct from the controller's state also named z.
# y is the dual variable.
# Minv supplies the precomputed system inverse.
# P has shape (..., n, n), q (..., n), A (m, n), bounds (..., m), and Minv (..., n, n).
# scalar or batched rho is supported.
# x0/z0/y0 provide warm starts.
# project onto constraint boxes by clipping.
# stop each problem independently when both primal max(abs(A*x-z)) and dual max(abs(rho*A.T*(z_new-z_old))) are below absolute tol.
# return (x, z, y, iterations, primal_residual, dual_residual).
# iteration limits can return an approximate solution.
# independent stopping makes batched results match individual solves.
# axes - n = decision variables, m = constraint rows, ... = leading batch axes.
def solver_admm_box_qp(
    P: np.ndarray,  # P = P (cost per x unit^2) - quadratic cost matrix - type float64 ndarray, shape (..., n, n)
    q: np.ndarray,  # q = q (cost per x unit) - linear cost vector - type float64 array-like, shape (..., n)
    A: np.ndarray,  # A = A (1) - constraint matrix shared by every problem - type float64 ndarray, shape (m, n)
    lo: np.ndarray,  # lo = lo (x units) - lower box on A*x - type float64 ndarray, broadcast to (..., m)
    hi: np.ndarray,  # hi = hi (x units) - upper box on A*x - type float64 ndarray, broadcast to (..., m)
    Minv: np.ndarray,  # Minv = Minv (x units^2 per cost) - precomputed (P + sigma*I + rho*A.T*A)^-1 - type float64 ndarray, broadcast to (..., n, n)
    rho: float | np.ndarray,  # rho = rho (same units as P) - ADMM penalty, scalar or one per problem - type float or float64 ndarray, broadcast to (...)
    sigma: float = 1e-9,  # sigma = sigma (same units as P) - ADMM regularization of the x update - type float
    alpha: float = 1.6,  # alpha = alpha (1) - ADMM relaxation - type float
    x0: np.ndarray | None = None,  # x0 = x_0 (x units) - warm start of x, or None for zeros - type float64 ndarray, broadcast to (..., n), or None
    z0: np.ndarray | None = None,  # z0 = z_0 (x units) - warm start of z, or None for clip(A*x0) - type float64 ndarray, shape (..., m), or None
    y0: np.ndarray | None = None,  # y0 = y_0 (cost per x unit) - warm start of the dual y, or None for zeros - type float64 ndarray, broadcast to (..., m), or None
    max_iter: int = 200,  # max_iter = iterations (1) - iteration limit - type int
    tol: float = 1e-6,  # tol = tol (x units and cost units) - absolute stop tolerance on the primal and dual residuals - type float
) -> tuple[
    np.ndarray,  # return[0] = x (x units) - decision vector - type float64 ndarray, shape (..., n)
    np.ndarray,  # return[1] = z (x units) - projected A*x auxiliary - type float64 ndarray, shape (..., m)
    np.ndarray,  # return[2] = y (cost per x unit) - dual variable - type float64 ndarray, shape (..., m)
    np.ndarray,  # return[3] = iterations (1) - iterations run by each problem - type int64 ndarray, shape (...)
    np.ndarray,  # return[4] = primal_residual (x units) - last max(abs(A*x-z)) of each problem - type float64 ndarray, shape (...)
    np.ndarray,  # return[5] = dual_residual (cost per x unit) - last max(abs(rho*A.T*(z_new-z_old))) of each problem - type float64 ndarray, shape (...)
]:
    # leading axes of q are the batch, its last axis the n decisions, and A has m rows.
    q = np.asarray(q, float)
    batch_shape = q.shape[:-1]
    n = q.shape[-1]
    m = A.shape[0]
    # x0/z0/y0 provide warm starts, otherwise x and y start at zero.
    x = np.zeros(batch_shape + (n,)) if x0 is None else np.array(np.broadcast_to(x0, batch_shape + (n,)), float)
    # broadcast the boxes to every problem.
    lo = np.broadcast_to(lo, batch_shape + (m,))
    hi = np.broadcast_to(hi, batch_shape + (m,))
    # without z0, z starts as A*x projected onto the boxes.
    z = np.clip(np.einsum("mn,...n->...m", A, x), lo, hi) if z0 is None else np.array(z0, float)
    # without y0, the dual starts at zero.
    y = np.zeros(batch_shape + (m,)) if y0 is None else np.array(np.broadcast_to(y0, batch_shape + (m,)), float)
    # scalar or batched rho is supported, with a trailing axis for the constraint rows.
    penalty = np.broadcast_to(np.asarray(rho, float), batch_shape)[..., None]
    Minv = np.broadcast_to(Minv, batch_shape + (n, n))
    # every problem starts active with no iterations and infinite residuals.
    active = np.ones(batch_shape, bool)
    iters = np.zeros(batch_shape, np.int64)
    primal_residual = np.full(batch_shape, np.inf)
    dual_residual = np.full(batch_shape, np.inf)
    # iteration limits can return an approximate solution.
    for it in range(1, max_iter + 1):
        # stop once every problem has converged.
        if not active.any():
            break
        active_axes = active[..., None]
        # x update - solve (P + sigma*I + rho*A.T*A)*x~ = sigma*x - q + A.T*(rho*z - y) with the precomputed inverse.
        rhs = sigma * x - q + np.einsum("mn,...m->...n", A, penalty * z - y)
        trial_solution = np.einsum("...ij,...j->...i", Minv, rhs)
        trial_constraints = np.einsum("mn,...n->...m", A, trial_solution)
        # over-relax x and A*x by alpha.
        x_new = alpha * trial_solution + (1.0 - alpha) * x
        relaxed_constraints = alpha * trial_constraints + (1.0 - alpha) * z
        # project onto constraint boxes by clipping, then take the dual ascent step.
        z_new = np.clip(relaxed_constraints + y / penalty, lo, hi)
        y_new = y + penalty * (relaxed_constraints - z_new)
        # dual max(abs(rho*A.T*(z_new-z_old))) and primal max(abs(A*x-z)) residuals of each problem.
        next_dual_residual = np.max(np.abs(penalty * np.einsum("mn,...m->...n", A, z_new - z)), axis=-1)
        next_primal_residual = np.max(np.abs(np.einsum("mn,...n->...m", A, x_new) - z_new), axis=-1)
        # only active problems take the new iterate, so a stopped problem keeps its result.
        x = np.where(active_axes, x_new, x)
        z = np.where(active_axes, z_new, z)
        y = np.where(active_axes, y_new, y)
        dual_residual = np.where(active, next_dual_residual, dual_residual)
        primal_residual = np.where(active, next_primal_residual, primal_residual)
        iters = np.where(active, it, iters)
        # stop each problem independently when both residuals are below absolute tol.
        active = active & ~((next_primal_residual < tol) & (next_dual_residual < tol))
    return (
        x,
        z,
        y,
        iters,
        primal_residual,
        dual_residual,
    )
