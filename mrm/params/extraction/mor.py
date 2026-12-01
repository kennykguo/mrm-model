# reduce a large heat-conduction model to a small set of thermal time constants.
# the FEM starts with M dT/dt + K T = B P.
# M stores heat capacity in J/K, K stores conductance in W/K, B distributes input power, and C averages the observed temperatures.
# its transfer matrix C (K + s M)^-1 B has units K/W.
# `assembly_rational_krylov_basis` builds a smaller space that preserves selected responses.
# `assembly_galerkin_modal` projects the FEM into it.
# for symmetric positive definite K and M, this projection preserves stable, passive thermal dynamics.
# `solver_fit_common_foster` compresses sampled responses into the runtime format —
# H(s) = sum_k r_k / (1 + s tau_k).
# all source-observer pairs share time constants
# tau_k in s.
# each pair has its own residues r_k in K/W.
# `Foster` evaluates frequency and step responses.
# the final residue fit preserves the DC gain.
# source and observer can be at different locations.
# a sum of signed exponentials can represent their diffusion delay.
# nonnegative residues are imposed only for pairs marked as driving-point responses.
# frequency arrays use Hz, time arrays use s, and s = j 2 pi f uses rad/s.
# this module is used by thermal_fem.py, outside the control simulation.
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
from numpy.typing import ArrayLike
import scipy.linalg as sla
import scipy.sparse as sp
import scipy.sparse.linalg as spla

__all__ = [
    "helper_log_shifts", "assembly_rational_krylov_basis", "assembly_galerkin_modal", "Foster", "solver_vector_fit_real", "solver_varpro_polish",
    "solver_fit_residues", "validation_time_errors", "validation_freq_errors", "helper_log_pole_grid", "solver_fit_common_foster", "solver_splu_factory",
    "helper_separate_poles",
]


# Foster model
# foster sum with shared real poles — H(s) = sum_k res[..., k] / (1 + s taus[k]).
# taus — (K,) time constants, s.
# res — residues, K/W, of any leading shape (for example (O, S, K) or (P, K)).
# the last axis runs over the poles.
# meta — free-form notes on how the model was made.
@dataclass
class Foster:
    taus: np.ndarray
    res: np.ndarray
    meta: dict = field(default_factory=dict)

    # store taus and res as float arrays and check that every residue row has one entry per pole.
    def __post_init__(
        self: Foster,  # self = H (K/W) - Foster sum being constructed from taus and res - type Foster
    ) -> None:  # return = None - raises ValueError when the last axis of res differs from the number of poles - type None
        self.taus = np.asarray(self.taus, float)
        self.res = np.asarray(self.res, float)
        # a residue array whose pole axis disagrees with taus cannot define the sum over k.
        if self.res.shape[-1] != self.taus.size:
            raise ValueError("last axis of res must match taus")

    # DC gain H(0) = sum_k r_k of every pair, K/W.
    @property
    def physics_dc_gain(
        self: Foster,  # self = H (K/W) - Foster sum with residues res and time constants taus - type Foster
    ) -> np.ndarray:  # return = H_0 (K/W) - steady-state gain of every pair - type float64 ndarray, shape res.shape[:-1]
        # at s = 0 every term 1 / (1 + s tau_k) equals 1, so H(0) is the residue sum over the pole axis.
        return self.res.sum(axis=-1)

    # complex frequency response at f (Hz).
    # returns shape res.shape[:-1] + (F,).
    # axes - F = frequency samples, K = shared poles.
    def physics_frequency_response(
        self: Foster,  # self = H (K/W) - Foster sum with residues res and time constants taus - type Foster
        f_hz: ArrayLike,  # f_hz = f (Hz) - evaluation frequencies - type float array-like, scalar or shape (F,)
    ) -> np.ndarray:  # return = H(j 2 pi f) (K/W) - complex response of every pair at each frequency - type complex128 ndarray, shape res.shape[:-1] + (F,)
        # s = j 2 pi f is the Laplace variable in rad/s.
        s = 2j * np.pi * np.atleast_1d(np.asarray(f_hz, float))
        # phi[k, f] = 1 / (1 + s tau_k) is the response of pole k at each frequency.
        phi = 1.0 / (1.0 + s[None, :] * self.taus[:, None])          # (K, F)
        # H = sum_k r_k phi_k contracts the pole axis of res with phi.
        return self.res @ phi

    # unit-step response sum_k r_k (1 - exp(-t/tau_k)).
    # shape res.shape[:-1] + (T,).
    # axes - T = time samples, K = shared poles.
    def physics_step_response(
        self: Foster,  # self = H (K/W) - Foster sum with residues res and time constants taus - type Foster
        t_s: ArrayLike,  # t_s = t (s) - times after the unit power step - type float array-like, scalar or shape (T,)
    ) -> np.ndarray:  # return = y (K/W) - unit-step response of every pair at each time - type float64 ndarray, shape res.shape[:-1] + (T,)
        # t is the time after the step in s.
        t = np.atleast_1d(np.asarray(t_s, float))
        # phi[k, t] = 1 - exp(-t / tau_k) is the unit-step response of pole k.
        phi = -np.expm1(-t[None, :] / self.taus[:, None])             # (K, T)
        # y = sum_k r_k phi_k contracts the pole axis of res with phi.
        return self.res @ phi

    # time, s, at which the step response first reaches `frac` of its DC value (default — 63 %), per pair.
    # a dense scan on a log time axis (t_lo to t_hi, s), then log-linear interpolation between the two samples that bracket the crossing.
    # NaN where the response never reaches `frac` (or already does at t_lo).
    def physics_time_to_fraction(
        self: Foster,  # self = H (K/W) - Foster sum with residues res and time constants taus - type Foster
        frac: float = 1 - np.exp(-1.0),  # frac = f_DC (1) - target fraction of the DC value - type float scalar
        t_lo: float = 1e-11,  # t_lo = t_lo (s) - first time of the logarithmic scan - type float scalar
        t_hi: float = 1e2,  # t_hi = t_hi (s) - last time of the logarithmic scan - type float scalar
    ) -> np.ndarray:  # return = t_frac (s) - first crossing time of every pair, NaN when no bracketed crossing exists - type float64 ndarray, shape res.shape[:-1]
        # t is a 4001-point logarithmic time grid in s from t_lo to t_hi.
        t = np.logspace(np.log10(t_lo), np.log10(t_hi), 4001)
        # y is the unit-step response of every pair on that grid in K/W.
        y = self.physics_step_response(t)
        dc = self.physics_dc_gain[..., None]
        # fraction = y / H(0) - a zero DC gain gives NaN, so that pair never reaches frac.
        fraction = y / np.where(dc == 0, np.nan, dc)
        responses = fraction.reshape(-1, t.size)
        crossing_times = np.full(responses.shape[0], np.nan)
        # scan each flattened pair for its first sample at or above frac.
        for i, row in enumerate(responses):
            idx = np.nonzero(row >= frac)[0]
            # NaN remains when the response never reaches frac or already reaches it at t_lo.
            if idx.size == 0 or idx[0] == 0:
                continue
            # j is the first sample at or above frac, so samples j-1 and j bracket the crossing.
            j = idx[0]
            # log-linear interpolation between samples j-1 and j
            x0, x1 = np.log(t[j - 1]), np.log(t[j])
            y0, y1 = row[j - 1], row[j]
            # with x = ln t, the crossing is t = exp(x0 + (frac - y0) (x1 - x0) / (y1 - y0)).
            crossing_times[i] = np.exp(x0 + (frac - y0) * (x1 - x0) / (y1 - y0))
        return crossing_times.reshape(self.res.shape[:-1])


# Krylov ROM
# real Krylov shifts sigma = 2 pi f (rad/s), log-spaced from f_lo to f_hi, plus sigma = 0 (the DC moments).
# axes - N = shifts.
def helper_log_shifts(
    f_lo_hz: float,  # f_lo_hz = f_lo (Hz) - lowest nonzero shift frequency - type float scalar
    f_hi_hz: float,  # f_hi_hz = f_hi (Hz) - highest shift frequency - type float scalar
    per_decade: float,  # per_decade = n_dec (1) - nonzero shifts per decade of frequency - type float scalar
    include_zero: bool = True,  # include_zero = zero_shift (1) - prepend sigma = 0 for the DC moments - type bool scalar
) -> np.ndarray:  # return = sigma (rad/s) - real Krylov shifts, with the zero shift first when included - type float64 ndarray, shape (N,)
    # n counts at least two log-spaced shifts, per_decade per decade with both ends included.
    n = max(2, int(round(np.log10(f_hi_hz / f_lo_hz) * per_decade)) + 1)
    # sigma = 2 pi f converts each log-spaced frequency to an angular shift.
    sig = 2 * np.pi * np.logspace(np.log10(f_lo_hz), np.log10(f_hi_hz), n)
    # include_zero prepends sigma = 0, whose blocks give the DC moments.
    return np.concatenate([[0.0], sig]) if include_zero else sig


# the default factorization — SuperLU with a symmetric fill-reducing ordering (the FEM pencils are symmetric).
# returns a solve(X) callable for X of shape (n,) or (n, m).
def solver_splu_factory(
    A: sp.spmatrix,  # A = K + sigma M (W/K) - shifted conductance pencil to factor - type scipy sparse matrix, shape (n, n)
    permc_spec: str = "MMD_AT_PLUS_A",  # permc_spec = ordering (1) - SuperLU column permutation name - type str
) -> Callable[[np.ndarray], np.ndarray]:  # return = solve (K/W) - applies A^-1 to right-hand sides of shape (n,) or (n, m) - type callable
    lu = spla.splu(sp.csc_matrix(A), permc_spec=permc_spec)
    return lu.solve


# grow an orthonormal basis without copying it after every new vector.
# V has shape (n, capacity).
# its first k columns are active.
# double capacity when full.
# two orthogonalization passes limit numerical loss of orthogonality.
class _GrowingBasis:

    # allocate room for cap basis vectors of length n with no active columns.
    def __init__(
        self: _GrowingBasis,  # self = basis (1) - growing orthonormal column store being initialized - type _GrowingBasis
        n: int,  # n = n (1) - length of each basis vector - type int scalar
        cap: int,  # cap = capacity (1) - initial number of allocated columns - type int scalar
    ) -> None:  # return = None - allocates V with shape (n, cap) and sets k to zero - type None
        self.V = np.empty((n, cap))
        self.k = 0          # number of basis vectors in use

    # orthonormalize the columns of X against the basis and add those with a relative remainder >= tol.
    # returns the number of columns kept.
    def assembly_append_orthonormal(
        self: _GrowingBasis,  # self = basis (1) - orthonormal column store with k active columns - type _GrowingBasis
        X: np.ndarray,  # X = X (any units) - candidate columns - type float ndarray, shape (n, m)
        tol: float,  # tol = epsilon (1) - smallest remainder norm, relative to the unit candidate, that is kept - type float scalar
    ) -> int:  # return = kept (1) - number of columns appended - type int scalar
        kept = 0
        # test candidates in order, so each one is orthogonalized against every column accepted before it.
        for j in range(X.shape[1]):
            # work on a float copy so the caller's X is not changed in place.
            x = np.array(X[:, j], float)
            input_norm = np.linalg.norm(x)
            # a non-finite or zero column has no direction to add.
            if not np.isfinite(input_norm) or input_norm == 0:
                continue
            # unit length makes the remainder norm below relative to the candidate.
            x /= input_norm
            active_basis = self.V[:, :self.k]
            for _ in range(2):          # twice-repeated classical Gram-Schmidt
                if self.k:
                    x -= active_basis @ (active_basis.T @ x)  # remove the projection of x onto the active columns.
            # the remainder norm is the part of the unit candidate outside the current span.
            remainder_norm = np.linalg.norm(x)
            # a remainder below tol lies numerically inside the span, so the column is dropped.
            if remainder_norm < tol:
                continue
            # a full store doubles its capacity before the new column is written.
            if self.k == self.V.shape[1]:
                self.V = np.concatenate([self.V, np.empty_like(self.V)], axis=1)
                active_basis = self.V[:, :self.k]
            # the normalized remainder becomes the next orthonormal column.
            self.V[:, self.k] = x / remainder_norm
            self.k += 1
            kept += 1
        return kept


# orthonormal basis of the block rational Krylov space span{(sM+K)^-1 B, [(sM+K)^-1 M]^m (sM+K)^-1 B}.
# one block per shift s in `shifts` (rad/s) and per moment m = 0 ..
# n_moments - 1.
# `factor(A)` must return a solve callable for (n, m) right-hand sides (SuperLU by default. an AMG-preconditioned CG for large 3-D systems).
# Columns whose remainder after orthogonalization is below `tol` are dropped.
# returns V (n, r) with V^T V = I.
# axes - Q = shifts, S = sources.
def assembly_rational_krylov_basis(
    K: sp.spmatrix,  # K = K (W/K) - FEM conductance matrix - type scipy sparse matrix, shape (n, n)
    M: sp.spmatrix,  # M = M (J/K) - FEM heat-capacity matrix - type scipy sparse matrix, shape (n, n)
    B: ArrayLike,  # B = B (1) - distribution of each source's power over the degrees of freedom - type float array-like, shape (n,) or (n, S)
    shifts: np.ndarray,  # shifts = sigma (rad/s) - real expansion points, zero for the DC moments - type float ndarray, shape (Q,)
    n_moments: int = 2,  # n_moments = m (1) - blocks per shift, counting (sigma M + K)^-1 B as the first - type int scalar
    factor: Callable[[sp.spmatrix], Callable[[np.ndarray], np.ndarray]] = solver_splu_factory,  # factor = factorize (1) - returns a solve callable of a shifted matrix for (n, m) right-hand sides - type callable
    tol: float = 1e-9,  # tol = epsilon (1) - relative remainder below which a column is dropped - type float scalar
    log: Callable[[str], None] | None = None,  # log = log (1) - progress printer, or None for no progress messages - type callable or None
) -> np.ndarray:  # return = V (1) - orthonormal basis with V^T V = I - type float64 ndarray, shape (n, r)
    B = np.asarray(B, float)
    # a single source vector becomes one column, so every solve sees an (n, S) block.
    if B.ndim == 1:
        B = B[:, None]
    # every shift and moment adds at most S columns, which bounds the basis size.
    basis = _GrowingBasis(B.shape[0], len(shifts) * n_moments * B.shape[1])
    # each shift contributes the block (sigma M + K)^-1 B and its higher moments.
    for sig in shifts:
        # the zero shift factors K alone for the DC moments.
        A = (K + sig * M) if sig else K
        solve = factor(A)
        X = np.asarray(solve(B), float).reshape(B.shape)
        kept = basis.assembly_append_orthonormal(X, tol)
        for _ in range(n_moments - 1):  # each further moment applies (sigma M + K)^-1 M to the previous block.
            X = np.asarray(solve(M @ X), float).reshape(B.shape)
            kept += basis.assembly_append_orthonormal(X, tol)
        del solve, A
        if log:  # report the columns kept at this shift and the basis size.
            log(f"  krylov shift {sig:.3e} rad/s: kept {kept}, basis {basis.k}")
    return np.ascontiguousarray(basis.V[:, :basis.k])


# galerkin projection of (K, M, B, C) on V, then diagonalized — the modal Foster model with res (O, S, r).
# each reduced eigenpair (lambda_k, x_k) gives the pole tau_k = 1 / lambda_k and the residues
# r_k = (C V x_k)(x_k^T V^T B) / lambda_k (x_k are M_r-normalized, x_k^T M_r x_k = 1, as scipy.linalg.eigh returns them).
# the reduced pencil is symmetrized before `scipy.linalg.eigh` (it is symmetric up to round-off).
# the poles are sorted slowest first.
# axes - O = observers, S = sources.
def assembly_galerkin_modal(
    K: sp.spmatrix,  # K = K (W/K) - FEM conductance matrix - type scipy sparse matrix, shape (n, n)
    M: sp.spmatrix,  # M = M (J/K) - FEM heat-capacity matrix - type scipy sparse matrix, shape (n, n)
    B: ArrayLike,  # B = B (1) - distribution of each source's power over the degrees of freedom - type float array-like, shape (n,) or (n, S)
    C: sp.spmatrix | ArrayLike,  # C = C (1) - observer averaging weights, one row per observer - type scipy sparse matrix or float array-like, shape (O, n)
    V: np.ndarray,  # V = V (1) - orthonormal projection basis - type float ndarray, shape (n, r)
) -> Foster:  # return = H (K/W) - modal Foster model with taus of shape (r,) and res of shape (O, S, r) - type Foster
    B = np.asarray(B, float)
    # a sparse observer matrix is densified, and an array-like one is converted directly.
    C = np.asarray(C.toarray() if sp.issparse(C) else C, float)
    # a single source vector becomes one column.
    if B.ndim == 1:
        B = B[:, None]
    # Kr = V^T K V and Mr = V^T M V are the reduced conductance and capacity matrices.
    Kr = V.T @ (K @ V)
    Mr = V.T @ (M @ V)
    # the reduced pencil is symmetric up to round-off, so symmetrize it before scipy.linalg.eigh.
    Kr = 0.5 * (Kr + Kr.T)
    Mr = 0.5 * (Mr + Mr.T)
    # rates lambda_k solve Kr x_k = lambda_k Mr x_k, with x_k^T Mr x_k = 1.
    rates, eigenvectors = sla.eigh(Kr, Mr)
    # tau_k = 1 / lambda_k needs every reduced rate to be positive.
    if np.any(rates <= 0):
        raise RuntimeError(f"non-positive reduced eigenvalue {rates.min():.3e}: K must be positive definite")
    # project the sources and observers onto each mode - x_k^T V^T B and C V x_k.
    modal_inputs = eigenvectors.T @ (V.T @ B)               # (r, S)
    modal_outputs = (C @ V) @ eigenvectors                    # (O, r)
    # r_k = (C V x_k)(x_k^T V^T B) / lambda_k for every observer and source pair.
    res = modal_outputs[:, None, :] * modal_inputs.T[None, :, :] / rates[None, None, :]
    order = np.argsort(-1.0 / rates)      # slowest first
    # tau_k = 1 / lambda_k, with the poles and residues ordered slowest first.
    return Foster(taus=1.0 / rates[order], res=res[..., order], meta={"method": "galerkin_rational_krylov",
                                                                       "order": int(rates.size)})


# fitting
# n log-spaced time constants, s, from tau_max down to tau_min (slowest first).
def helper_log_pole_grid(
    tau_min: float,  # tau_min = tau_min (s) - fastest time constant - type float scalar
    tau_max: float,  # tau_max = tau_max (s) - slowest time constant - type float scalar
    n: int,  # n = n (1) - number of time constants - type int scalar
) -> np.ndarray:  # return = tau (s) - log-spaced time constants, slowest first - type float64 ndarray, shape (n,)
    return np.logspace(np.log10(tau_max), np.log10(tau_min), n)


# common-pole vector fitting with real poles.
# inputs — f_hz (F,).
# H (P, F) complex responses.
# weights (P, F) or (F,), positive.
# taus0 (K,) initial time constants, s.
# it fits H_p(s) ~ sum_k c_pk / (s + a_k), with the poles a_k = 1 / tau_k shared by every response p.
# the fit is strictly proper, because a thermal transfer function goes to zero at infinite frequency.
# each iteration solves the least-squares problem of the weighting function sigma(s) = 1 + sum_k ct_k / (s + a_k)
# in the fast multi-response QR form.
# then it moves the poles to the zeros z of sigma.
# each new pole is |Re z| — real (a heat-conduction pencil has real poles only) and stable.
# the poles are clipped to `tau_bounds` (s), and neighbours closer than a factor 1.02 are pushed apart.
# returns (taus, history) — taus sorted slowest first, history the largest |d ln tau| of each iteration.
# axes - F = frequency samples, K = poles, P = responses.
def solver_vector_fit_real(
    f_hz: ArrayLike,  # f_hz = f (Hz) - fit frequencies - type float array-like, shape (F,)
    H: ArrayLike,  # H = H (K/W) - complex responses to fit - type complex array-like, shape (P, F) or (F,)
    weights: ArrayLike,  # weights = w (inverse units of H) - positive weights of the frequency samples - type float array-like, broadcast to (P, F)
    taus0: ArrayLike,  # taus0 = tau_0 (s) - initial time constants - type float array-like, shape (K,)
    n_iter: int = 30,  # n_iter = n_iter (1) - maximum pole-relocation iterations - type int scalar
    tau_bounds: tuple[float, float] = (1e-10, 1e3),  # tau_bounds = (tau_lo, tau_hi) (s) - limits on the fitted time constants - type tuple of two float
    tol: float = 1e-4,  # tol = epsilon (1) - largest |d ln tau| that ends the iteration - type float scalar
    log: Callable[[str], None] | None = None,  # log = log (1) - progress printer, or None for no progress messages - type callable or None
) -> tuple[
    np.ndarray,  # return[0] = tau (s) - fitted shared time constants, slowest first - type float64 ndarray, shape (K,)
    list[float],  # return[1] = history (1) - largest |d ln tau| of each iteration - type list of float
]:
    # s = j 2 pi f is the Laplace variable at each frequency in rad/s.
    s = 2j * np.pi * np.asarray(f_hz, float)
    H = np.atleast_2d(np.asarray(H, complex))
    W = np.broadcast_to(np.asarray(weights, float), H.shape)
    a = 1.0 / np.sort(np.asarray(taus0, float))[::-1]          # poles, 1/s
    K = a.size
    hist = []
    # the pole bounds a = 1 / tau invert the time-constant bounds.
    a_lo, a_hi = 1.0 / tau_bounds[1], 1.0 / tau_bounds[0]
    # each iteration moves the shared poles to the zeros of sigma(s).
    for it in range(n_iter):
        Phi = 1.0 / (s[:, None] + a[None, :])                       # (F, K) partial fractions
        rows, rhs = [], []
        # reduce each response to rows that constrain only the shared ct.
        for p in range(H.shape[0]):
            # Unknowns [c_p (K), ct (K)] - w (Phi c_p - H_p Phi ct) = w H_p.
            # a QR of the real form of each response eliminates its own c_p - the lower-right block R[K:, K:] constrains only the shared ct.
            w = W[p]
            A = np.hstack([Phi * w[:, None], -(H[p] * w)[:, None] * Phi])
            b = H[p] * w
            # stack real and imaginary parts so the least-squares problem is real.
            Ar = np.vstack([A.real, A.imag])
            br = np.concatenate([b.real, b.imag])
            Q, R = np.linalg.qr(Ar)
            qb = Q.T @ br
            # keep the lower-right block and its right-hand side, which involve only ct.
            rows.append(R[K:, K:])
            rhs.append(qb[K:])
        # solve the stacked ct rows of every response as one least-squares problem.
        Rs = np.vstack(rows)
        rs = np.concatenate(rhs)
        ct, *_ = np.linalg.lstsq(Rs, rs, rcond=None)
        # zeros of sigma(s) - the eigenvalues of diag(-a) - 1 ct^T
        z = np.linalg.eigvals(np.diag(-a) - np.outer(np.ones(K), ct))
        # each new pole is |Re z|, real and stable, clipped to the bounds and sorted.
        a_new = np.abs(z.real)
        a_new = np.clip(a_new, a_lo, a_hi)
        a_new = np.sort(a_new)
        # separate coincident poles (keeps the basis well conditioned)
        for k in range(1, K):
            if a_new[k] <= a_new[k - 1] * 1.02:  # a neighbour within a factor 1.02 moves up to exactly that ratio.
                a_new[k] = a_new[k - 1] * 1.02
        # change is the largest |d ln a| between iterations, which equals the largest |d ln tau|.
        change = float(np.max(np.abs(np.log(a_new) - np.log(np.sort(a)))))
        hist.append(change)
        if log:  # report the pole movement of this iteration.
            log(f"  VF iter {it}: max |d ln tau| = {change:.2e}")
        a = a_new
        # the poles have converged when no time constant moves by tol in log.
        if change < tol:
            break
    # tau = 1 / a, sorted slowest first.
    return (
        np.sort(1.0 / a)[::-1],
        hist,
    )


# basis functions of a Foster sum on fixed poles — Pf[f, k] = 1 / (1 + s tau_k) at s = 2 pi j f, and the unit-step responses Pt[t, k] = 1 - exp(-t / tau_k).
# so H = Pf @ r and y = Pt @ r.
# axes - F = frequency samples, K = poles, T = time samples.
def _assembly_foster_design(
    taus: np.ndarray,  # taus = tau (s) - fixed shared time constants - type float ndarray, shape (K,)
    f_hz: ArrayLike,  # f_hz = f (Hz) - frequency samples - type float array-like, shape (F,)
    t_s: ArrayLike,  # t_s = t (s) - step-response sample times - type float array-like, shape (T,)
) -> tuple[
    np.ndarray,  # return[0] = Pf (1) - pole terms 1 / (1 + s tau_k) at each frequency - type complex128 ndarray, shape (F, K)
    np.ndarray,  # return[1] = Pt (1) - unit-step terms 1 - exp(-t / tau_k) at each time - type float64 ndarray, shape (T, K)
]:
    # s = j 2 pi f is the Laplace variable in rad/s.
    s = 2j * np.pi * np.asarray(f_hz, float)
    Pf = 1.0 / (1.0 + s[:, None] * taus[None, :])                  # (F, K)
    Pt = -np.expm1(-np.asarray(t_s, float)[:, None] / taus[None, :])  # (T, K)
    return (
        Pf,
        Pt,
    )


# residues on fixed shared poles, per response, with sum_k r_k = dc exactly.
# inputs — Hf (P, F) complex responses with weights wf (P, F).
# Yt (P, T) step responses with weights wt (P, T).
# dc (P,) exact DC gains.
# it minimizes sum |wf (Phi_f r - Hf)|^2 + sum |wt (Phi_t r - Yt)|^2 subject to 1^T r = dc (null-space method).
# `nonneg` (P,) bool marks the responses whose residues must be >= 0 (driving-point pairs, whose exact residues are positive).
# those are solved with bounds and a heavily weighted DC row, then rescaled to the exact DC.
# returns res (P, K) and the weighted RMS residual of each response.
# axes - F = frequency samples, K = poles, P = responses, T = time samples.
def solver_fit_residues(
    taus: ArrayLike,  # taus = tau (s) - fixed shared time constants - type float array-like, shape (K,)
    f_hz: ArrayLike,  # f_hz = f (Hz) - frequency samples - type float array-like, shape (F,)
    Hf: ArrayLike,  # Hf = H (K/W) - complex frequency responses - type complex array-like, shape (P, F) or (F,)
    wf: ArrayLike,  # wf = w_f (inverse units of Hf) - weights of the frequency samples - type float array-like, broadcast to (P, F)
    t_s: ArrayLike,  # t_s = t (s) - step-response sample times - type float array-like, shape (T,)
    Yt: ArrayLike,  # Yt = Y (K/W) - unit-step responses - type float array-like, shape (P, T) or (T,)
    wt: ArrayLike,  # wt = w_t (inverse units of Yt) - weights of the step samples - type float array-like, broadcast to (P, T)
    dc: np.ndarray,  # dc = H_0 (K/W) - exact DC gain imposed on each response - type float ndarray, shape (P,)
    nonneg: ArrayLike | None = None,  # nonneg = driving_point (1) - responses whose residues must be >= 0, or None for none - type bool array-like, shape (P,), or None
) -> tuple[
    np.ndarray,  # return[0] = r (K/W) - residues of each response with sum_k r_k = dc - type float64 ndarray, shape (P, K)
    np.ndarray,  # return[1] = rms (1) - weighted RMS residual of each response - type float64 ndarray, shape (P,)
]:
    from scipy.optimize import lsq_linear

    taus = np.asarray(taus, float)
    K = taus.size
    # Pf and Pt map residues to frequency and step responses on the fixed poles.
    Pf, Pt = _assembly_foster_design(taus, f_hz, t_s)
    Hf = np.atleast_2d(Hf)
    Yt = np.atleast_2d(Yt)
    P = Hf.shape[0]
    wf = np.broadcast_to(wf, Hf.shape)
    wt = np.broadcast_to(wt, Yt.shape)
    # without nonneg every response uses the unbounded null-space solve.
    nonnegative_pairs = np.zeros(P, bool) if nonneg is None else np.asarray(nonneg, bool)
    # Null-space method - r = r0 + N z, with r0 = dc e_K meeting the DC constraint and the columns of N spanning {r : 1^T r = 0}.
    # then z is free, and an ordinary least-squares solve gives it.
    N = np.vstack([np.eye(K - 1), -np.ones((1, K - 1))])            # 1^T N = 0
    eK = np.zeros(K)
    eK[-1] = 1.0
    res = np.zeros((P, K))
    rms = np.zeros(P)
    # each response gets its own residues on the shared poles.
    for p in range(P):
        # real least-squares rows - weighted Re and Im of the frequency samples, then the weighted step samples
        A = np.vstack([(Pf * wf[p][:, None]).real, (Pf * wf[p][:, None]).imag, Pt * wt[p][:, None]])
        y = np.concatenate([(Hf[p] * wf[p]).real, (Hf[p] * wf[p]).imag, Yt[p] * wt[p]])
        if nonnegative_pairs[p]:
            # bounded solve - the DC constraint enters as one row with a weight far above every data row
            wd = 1e3 * np.sqrt(A.shape[0]) * np.abs(A).max() / max(abs(dc[p]), 1e-300)
            A2 = np.vstack([A, wd * np.ones((1, K))])
            y2 = np.concatenate([y, [wd * dc[p]]])
            r = np.clip(lsq_linear(A2, y2, bounds=(0.0, np.inf), method="bvls").x, 0.0, None)
            # rescale to the exact DC gain, or spread it evenly when every bounded residue is zero.
            r = r * (dc[p] / r.sum()) if r.sum() > 0 else np.full(K, dc[p] / K)
            res[p] = r
        else:  # r = r0 + N z meets 1^T r = dc exactly, so z comes from an ordinary least-squares solve.
            r0 = dc[p] * eK
            z, *_ = np.linalg.lstsq(A @ N, y - A @ r0, rcond=None)
            res[p] = r0 + N @ z
        # weighted RMS misfit of the fitted residues over every real row of this response.
        rms[p] = np.sqrt(np.mean((A @ res[p] - y) ** 2))
    return (
        res,
        rms,
    )


# x -> tau (fastest first).
# axes - K = poles.
def _packing_unpack_taus(
    x: np.ndarray,  # x = x (mixed units) - ln of the shortest time constant in s, then the log-gaps g_k - type float ndarray, shape (K,)
) -> np.ndarray:  # return = tau (s) - time constants, fastest first - type float64 ndarray, shape (K,)
    # log tau_k is x_0 plus the sum of the first k log-gaps.
    return np.exp(x[0] + np.concatenate([[0.0], np.cumsum(x[1:])]))


# weighted frequency and step misfit after the residue fit on the poles encoded by x.
# axes - F = frequency samples, K = poles, P = responses, T = time samples.
def _solver_weighted_residual(
    x: np.ndarray,  # x = x (mixed units) - ln of the shortest time constant in s, then the log-gaps g_k - type float ndarray, shape (K,)
    f_hz: ArrayLike,  # f_hz = f (Hz) - frequency samples - type float array-like, shape (F,)
    Hf: ArrayLike,  # Hf = H (K/W) - complex frequency responses - type complex array-like, shape (P, F)
    wf: ArrayLike,  # wf = w_f (inverse units of Hf) - weights of the frequency samples - type float array-like, broadcast to (P, F)
    t_s: ArrayLike,  # t_s = t (s) - step-response sample times - type float array-like, shape (T,)
    Yt: ArrayLike,  # Yt = Y (K/W) - unit-step responses - type float array-like, shape (P, T)
    wt: ArrayLike,  # wt = w_t (inverse units of Yt) - weights of the step samples - type float array-like, broadcast to (P, T)
    dc: np.ndarray,  # dc = H_0 (K/W) - exact DC gain imposed on each response - type float ndarray, shape (P,)
    nonneg: ArrayLike | None,  # nonneg = driving_point (1) - responses whose residues must be >= 0, or None for none - type bool array-like, shape (P,), or None
) -> np.ndarray:  # return = m (1) - real and imaginary frequency misfits, then step misfits - type float64 ndarray, length 2*P*F + P*T
    taus = _packing_unpack_taus(x)
    Pf, Pt = _assembly_foster_design(taus, f_hz, t_s)
    # the exact-DC residue fit eliminates the residues for these poles.
    res, _ = solver_fit_residues(taus, f_hz, Hf, wf, t_s, Yt, wt, dc, nonneg=nonneg)
    # weighted misfits of the fitted frequency and step responses.
    mf = (res @ Pf.T - Hf) * wf
    mt = (res @ Pt.T - Yt) * wt
    # least_squares takes a real vector, so the complex misfit is split into two parts.
    return np.concatenate([mf.real.ravel(), mf.imag.ravel(), mt.ravel()])


# variable-projection refinement of the shared poles on the combined weighted residual (residues eliminated).
# the parameters are x = [log tau_1, g_2, ..., g_K], with tau_1 the shortest time constant and the log-gaps
# g_k = log tau_k - log tau_(k-1) >= ln(min_ratio).
# so adjacent time constants can never cluster.
# this keeps the residues of the fitted Foster sum from cancelling — a near-coincident pair can emulate a t exp(-t/tau) term with residues many times the DC gain.
# for each x the residues come from `solver_fit_residues`.
# if the optimizer does not lower the cost, the start poles (after spacing and clipping) are kept.
# returns (taus slowest first, info).
# axes - F = frequency samples, K = poles, P = responses, T = time samples.
def solver_varpro_polish(
    taus0: ArrayLike,  # taus0 = tau_0 (s) - starting time constants - type float array-like, shape (K,)
    f_hz: ArrayLike,  # f_hz = f (Hz) - frequency samples - type float array-like, shape (F,)
    Hf: ArrayLike,  # Hf = H (K/W) - complex frequency responses - type complex array-like, shape (P, F)
    wf: ArrayLike,  # wf = w_f (inverse units of Hf) - weights of the frequency samples - type float array-like, broadcast to (P, F)
    t_s: ArrayLike,  # t_s = t (s) - step-response sample times - type float array-like, shape (T,)
    Yt: ArrayLike,  # Yt = Y (K/W) - unit-step responses - type float array-like, shape (P, T)
    wt: ArrayLike,  # wt = w_t (inverse units of Yt) - weights of the step samples - type float array-like, broadcast to (P, T)
    dc: np.ndarray,  # dc = H_0 (K/W) - exact DC gain imposed on each response - type float ndarray, shape (P,)
    tau_bounds: tuple[float, float] = (1e-10, 1e3),  # tau_bounds = (tau_lo, tau_hi) (s) - limits on the time constants - type tuple of two float
    max_nfev: int = 60,  # max_nfev = n_eval (1) - maximum residual evaluations by least_squares - type int scalar
    min_ratio: float = 1.5,  # min_ratio = rho_min (1) - smallest allowed ratio of adjacent time constants - type float scalar
    nonneg: ArrayLike | None = None,  # nonneg = driving_point (1) - responses whose residues must be >= 0, or None for none - type bool array-like, shape (P,), or None
    log: Callable[[str], None] | None = None,  # log = log (1) - progress printer, or None for no progress messages - type callable or None
) -> tuple[
    np.ndarray,  # return[0] = tau (s) - polished time constants, slowest first - type float64 ndarray, shape (K,)
    dict,  # return[1] = info (mixed units) - start and final cost, evaluations, optimizer status and min_ratio - type dict
]:
    from scipy.optimize import least_squares

    # each log-gap g_k must be at least ln(min_ratio).
    min_log_gap = np.log(min_ratio)
    # least_squares passes these fixed data to the residual after x.
    residual_inputs = {"f_hz": f_hz, "Hf": Hf, "wf": wf, "t_s": t_s, "Yt": Yt, "wt": wt, "dc": dc, "nonneg": nonneg}

    # start from the input poles spaced just beyond min_ratio, fastest first.
    t0 = np.sort(np.asarray(taus0, float))
    t0 = np.sort(helper_separate_poles(t0, min_ratio * 1.0001))
    # x0 = [log tau_1, log-gaps], with any gap below its lower bound raised just above it.
    x0 = np.concatenate([[np.log(t0[0])], np.maximum(np.diff(np.log(t0)), min_log_gap * 1.0001)])
    # log tau_1 stays within tau_bounds, and each log-gap lies between ln(min_ratio) and the full bound range.
    lower_bounds = np.concatenate([[np.log(tau_bounds[0])], np.full(t0.size - 1, min_log_gap)])
    upper_bounds = np.concatenate([[np.log(tau_bounds[1])], np.full(t0.size - 1,
        np.log(tau_bounds[1] / tau_bounds[0]))])
    x0 = np.clip(x0, lower_bounds + 1e-9, upper_bounds - 1e-9)
    # cost0 = 0.5 r0 . r0 uses the same definition as the least_squares cost.
    r0 = _solver_weighted_residual(x0, **residual_inputs)
    solution = least_squares(_solver_weighted_residual, x0, bounds=(lower_bounds, upper_bounds), max_nfev=max_nfev, x_scale=1.0,
        diff_step=1e-4, kwargs=residual_inputs)
    info = {"cost0": float(0.5 * r0 @ r0), "cost": float(solution.cost), "nfev": int(solution.nfev),
        "status": int(solution.status),
            "min_ratio": min_ratio}
    if log:  # report the cost before and after the polish.
        log(f"  varpro: cost {info['cost0']:.3e} -> {info['cost']:.3e} in {info['nfev']} evaluations")
    # the start poles are kept when the optimizer does not lower the cost.
    taus = _packing_unpack_taus(solution.x) if info["cost"] <= info["cost0"] else _packing_unpack_taus(x0)
    # return the time constants slowest first.
    return (
        np.sort(taus)[::-1],
        info,
    )


# separate close time constants while retaining their geometric centre.
# try up to 50 passes to enforce `min_ratio` between neighbours.
# no poles are merged.
# this limits large opposite residues from nearly identical poles.
# return time constants sorted from slowest to fastest.
# axes - K = poles.
def helper_separate_poles(
    taus: ArrayLike,  # taus = tau (s) - time constants to separate - type float array-like, shape (K,)
    min_ratio: float = 1.15,  # min_ratio = rho_min (1) - smallest allowed ratio of adjacent time constants - type float scalar
) -> np.ndarray:  # return = tau (s) - separated time constants, slowest first - type float64 ndarray, shape (K,)
    t = np.sort(np.asarray(taus, float))[::-1].copy()
    # each pass moves every close neighbour pair apart.
    for _ in range(50):
        moved = False
        # neighbours are ordered slowest first, so t[k - 1] / t[k] >= 1.
        for k in range(1, t.size):
            if t[k - 1] / t[k] < min_ratio:  # a close pair moves apart to min_ratio about its geometric centre c.
                c = np.sqrt(t[k - 1] * t[k])
                t[k - 1], t[k] = c * np.sqrt(min_ratio), c / np.sqrt(min_ratio)
                moved = True
        # a pass that moved nothing leaves every neighbour at or above min_ratio.
        if not moved:
            break
        # moving a pair can reorder it against its neighbours, so sort slowest first again.
        t = np.sort(t)[::-1]
    return t


# step-response error max_t |y_model - y_ref| / |dc_ref| over t_lo <= t <= t_hi (s), per pair.
# the result has the leading shape of model.res.
# axes - T = time samples.
def validation_time_errors(
    model: Foster,  # model = H (K/W) - Foster model under test - type Foster
    t_s: ArrayLike,  # t_s = t (s) - reference sample times - type float array-like, shape (T,)
    Yref: ArrayLike,  # Yref = Y_ref (K/W) - reference unit-step responses - type float array-like, shape res.shape[:-1] + (T,)
    dc_ref: ArrayLike,  # dc_ref = H_0_ref (K/W) - reference DC gains that scale the error - type float array-like, broadcast to res.shape[:-1]
    t_lo: float = 1e-8,  # t_lo = t_lo (s) - start of the compared window - type float scalar
    t_hi: float = 1e-2,  # t_hi = t_hi (s) - end of the compared window - type float scalar
) -> np.ndarray:  # return = e_t (1) - largest step error relative to the DC gain of every pair - type float64 ndarray, shape res.shape[:-1]
    t = np.asarray(t_s, float)
    # widen the window by a relative 1e-9 so samples at t_lo and t_hi survive round-off.
    in_window = (t >= t_lo * (1 - 1e-9)) & (t <= t_hi * (1 + 1e-9))
    y = model.physics_step_response(t[in_window])
    # the largest absolute error over the window, divided by |dc_ref|.
    relative_error = np.max(np.abs(y - np.asarray(Yref)[..., in_window]), axis=-1) / np.abs(dc_ref)
    return relative_error


# magnitude (dB) and phase (deg) error of the model against Href at f, per pair.
# if `band_floor` is given, only the frequencies where |Href| >= band_floor |dc_ref| count.
# this is for the cross terms — their response falls into numerical noise long before 1 MHz.
# returns (max |dB|, max |deg|, the highest frequency used, Hz).
# axes - F = frequency samples.
def validation_freq_errors(
    model: Foster,  # model = H (K/W) - Foster model under test - type Foster
    f_hz: ArrayLike,  # f_hz = f (Hz) - reference frequencies - type float array-like, shape (F,)
    Href: ArrayLike,  # Href = H_ref (K/W) - reference complex responses - type complex array-like, shape res.shape[:-1] + (F,)
    band_floor: float | None = None,  # band_floor = b (1) - count only |Href| >= b |dc_ref|, or None to count every frequency - type float scalar or None
    dc_ref: ArrayLike | None = None,  # dc_ref = H_0_ref (K/W) - reference DC gains for band_floor, or None when band_floor is None - type float array-like, broadcast to res.shape[:-1], or None
) -> tuple[
    np.ndarray,  # return[0] = e_dB (dB) - largest magnitude error of every pair - type float64 ndarray, shape res.shape[:-1]
    np.ndarray,  # return[1] = e_deg (deg) - largest phase error of every pair - type float64 ndarray, shape res.shape[:-1]
    np.ndarray,  # return[2] = f_max (Hz) - highest frequency that entered the errors of every pair - type float64 ndarray, shape res.shape[:-1]
]:
    Hm = model.physics_frequency_response(f_hz)
    Href = np.asarray(Href)
    # the ratio H_model / H_ref gives the magnitude error in dB and the phase error in degrees.
    ratio = Hm / Href
    db = 20 * np.log10(np.abs(ratio))
    deg = np.degrees(np.angle(ratio))
    if band_floor is not None:  # count only the frequencies where |Href| >= band_floor |dc_ref|.
        mask = np.abs(Href) >= band_floor * np.abs(np.asarray(dc_ref))[..., None]
    else:  # without a floor every frequency counts.
        mask = np.ones_like(db, bool)
    # excluded frequencies contribute zero error.
    db = np.where(mask, np.abs(db), 0.0)
    deg = np.where(mask, np.abs(deg), 0.0)
    f = np.broadcast_to(np.asarray(f_hz, float), mask.shape)
    # f_max is the highest counted frequency, or 0 when none counts.
    fmax = np.max(np.where(mask, f, 0.0), axis=-1)
    return (
        db.max(axis=-1),
        deg.max(axis=-1),
        fmax,
    )


# common real-pole Foster fit of P responses (the thermal_rom/1 form).
# returns (taus, res (P, K), info).
# inputs — f_hz (F,) and Hf (P, F) complex frequency data.
# t_s (T,) and Yt (P, T) step data.
# dc (P,) exact DC gains (imposed).
# n_poles initial poles log-spaced over [tau_min, tau_max], s.
# each response is weighted relative to itself.
# in frequency the weight is 1 / max(|H|, floor |dc|) — relative accuracy down to the floor (floor_vf for the vector fit, floor_fit for the polish and the final residues).
# in time it is time_weight / |dc| / sqrt(T / F) — the error relative to the steady state, each squared time residual has a factor F / T so duplicating the time grid does not increase its weight relative to the frequency grid.
# `polish_idx` selects the responses used by the variable-projection polish (default — all).
# Without the polish, the vector-fitting poles are only spaced apart (helper_separate_poles).
# axes - F = frequency samples, K = poles, P = responses, T = time samples, I = polished responses.
def solver_fit_common_foster(
    f_hz: ArrayLike,  # f_hz = f (Hz) - frequency samples - type float array-like, shape (F,)
    Hf: ArrayLike,  # Hf = H (K/W) - complex frequency responses - type complex array-like, shape (P, F)
    t_s: ArrayLike,  # t_s = t (s) - step-response sample times - type float array-like, shape (T,)
    Yt: ArrayLike,  # Yt = Y (K/W) - unit-step responses - type float array-like, shape (P, T)
    dc: ArrayLike,  # dc = H_0 (K/W) - exact DC gain imposed on each response - type float array-like, shape (P,)
    n_poles: int,  # n_poles = K (1) - number of shared poles - type int scalar
    tau_min: float,  # tau_min = tau_min (s) - fastest initial time constant - type float scalar
    tau_max: float,  # tau_max = tau_max (s) - slowest initial time constant - type float scalar
    floor_vf: float = 1e-2,  # floor_vf = floor_vf (1) - weight floor relative to |dc| for the vector fit - type float scalar
    floor_fit: float = 1e-3,  # floor_fit = floor_fit (1) - weight floor relative to |dc| for the polish and final residues - type float scalar
    time_weight: float = 1.0,  # time_weight = w_time (1) - weight of the step samples relative to the frequency samples - type float scalar
    polish_idx: ArrayLike | None = None,  # polish_idx = I_polish (1) - response rows used by the polish, or None for every row - type int array-like, shape (I,), or None
    polish: bool = True,  # polish = polish (1) - run the variable-projection polish of the poles - type bool scalar
    vf_iter: int = 30,  # vf_iter = n_iter (1) - maximum vector-fitting iterations - type int scalar
    nonneg: ArrayLike | None = None,  # nonneg = driving_point (1) - responses whose residues must be >= 0, or None for none - type bool array-like, shape (P,), or None
    min_ratio: float = 1.5,  # min_ratio = rho_min (1) - smallest allowed ratio of adjacent time constants - type float scalar
    log: Callable[[str], None] | None = None,  # log = log (1) - progress printer, or None for no progress messages - type callable or None
) -> tuple[
    np.ndarray,  # return[0] = tau (s) - shared time constants, slowest first - type float64 ndarray, shape (K,)
    np.ndarray,  # return[1] = r (K/W) - residues of each response with sum_k r_k = dc - type float64 ndarray, shape (P, K)
    dict,  # return[2] = info (mixed units) - vector-fit, polish and residue-fit diagnostics - type dict
]:
    # each response is weighted relative to its own DC gain.
    dc = np.asarray(dc, float)
    Hf = np.asarray(Hf, complex)
    Yt = np.asarray(Yt, float)
    abs_dc = np.abs(dc)[:, None]
    # in frequency the weight is 1 / max(|H|, floor |dc|), relative accuracy down to the floor.
    w_vf = 1.0 / np.maximum(np.abs(Hf), floor_vf * abs_dc)
    w_fit = 1.0 / np.maximum(np.abs(Hf), floor_fit * abs_dc)
    # multiply each time residual by sqrt(F/T) so adding time samples alone does not increase their total squared weight.
    # each frequency sample contributes the squared magnitude of its complex residual.
    w_t = np.broadcast_to(time_weight / abs_dc, Yt.shape) / np.sqrt(max(Yt.shape[1], 1) / max(Hf.shape[1], 1))
    # start from log-spaced poles and let the vector fit move them up to a decade beyond either limit.
    taus0 = helper_log_pole_grid(tau_min, tau_max, n_poles)
    taus_vf, history = solver_vector_fit_real(f_hz, Hf, w_vf, taus0, n_iter=vf_iter,
                                    tau_bounds=(tau_min / 10, tau_max * 10), log=log)
    # history is empty only when no vector-fitting iteration ran.
    info = {"vf_iterations": len(history), "vf_last_change": history[-1] if history else None,
            "taus_vf_s": taus_vf.tolist(), "n_poles": int(n_poles)}
    taus = taus_vf
    # the variable-projection polish refines the poles on the selected responses.
    if polish:
        # polish_idx defaults to every response.
        idx = np.arange(Hf.shape[0]) if polish_idx is None else np.asarray(polish_idx)
        # the driving-point marks follow the selected rows, or stay None.
        nn_idx = None if nonneg is None else np.asarray(nonneg, bool)[idx]
        taus, polish_info = solver_varpro_polish(taus, f_hz, Hf[idx], w_fit[idx], t_s, Yt[idx], w_t[idx], dc[idx],
                                    tau_bounds=(tau_min / 10, tau_max * 10), min_ratio=min_ratio, nonneg=nn_idx,
                                    log=log)
        info["varpro"] = polish_info
    else:  # without the polish, the vector-fitting poles are only spaced apart.
        taus = helper_separate_poles(taus, min_ratio=min_ratio)
    # the final residues on these poles impose the exact DC gains.
    res, rms = solver_fit_residues(taus, f_hz, Hf, w_fit, t_s, Yt, w_t, dc, nonneg=nonneg)
    info["fit_rms_max"] = float(rms.max())
    # a single pole has no neighbour ratio.
    info["min_pole_ratio"] = float(np.min(np.sort(taus)[1:] / np.sort(taus)[:-1])) if taus.size > 1 else None
    # max_k |r_k| / |H(0)| - large values mean large residues of opposite sign that cancel.
    info["max_abs_residue_over_dc"] = float(np.max(np.abs(res).max(axis=1) / np.abs(dc)))
    return (
        taus,
        res,
        info,
    )
