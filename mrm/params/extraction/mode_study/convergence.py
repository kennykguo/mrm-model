# Estimate a limiting value and discretization error from a sequence of meshes.
from __future__ import annotations

from typing import Callable, Sequence

import numpy as np


# g(p) is zero at the order that reproduces the observed ratio of changes between the three finest levels.
def physics_change_ratio_residual(
    pp: float,  # pp = p (1) - trial convergence order - type float scalar
    h1: float,  # h1 = h1 (mesh units) - finest mesh size - type float scalar
    h2: float,  # h2 = h2 (mesh units) - second mesh size - type float scalar
    h3: float,  # h3 = h3 (mesh units) - third mesh size - type float scalar
    ratio: float,  # ratio = (f3 - f2)/(f2 - f1) (1) - observed ratio of successive changes - type float scalar
) -> (
    float  # return = g (1) - power-law ratio minus the observed ratio - type float scalar
):
    # g(p) = (h3^p - h2^p) / (h2^p - h1^p) - ratio.
    return (h3 ** pp - h2 ** pp) / (h2 ** pp - h1 ** pp) - ratio


# richardson extrapolation of f(h) = f0 + C h^p from the three finest levels (or from two, with a fixed p).
# returns f0, the order p, the error estimate of the finest value err = |f_finest - f0| and the full table.
# when the changes are not monotone, f0 is the finest value and err the larger of the two changes between the three finest levels.
# when no order p in [0.05, 12] fits, f0 is the finest value and err the finest change.
# axes - L = mesh levels.
def validation_richardson_extrapolation(
    h: Sequence[float],  # h = h (mesh units) - mesh size of each level - type Sequence[float], length L
    f: Sequence[float],  # f = f (quantity units) - computed value at each level - type Sequence[float], length L
    p: float | None = None,  # p = p (1) - fixed convergence order, or None to fit it from three levels - type float | None
) -> (
    dict  # return = extrapolation (quantity units) - sorted h and f, f0, order p, err, and the monotone flag when tested - type dict
):
    h = np.asarray(h, float)
    f = np.asarray(f, float)
    # Each mesh size needs one finite result so a failed optical solve cannot masquerade as convergence.
    if h.ndim != 1 or f.shape != h.shape or not h.size or not np.all(np.isfinite(f)):
        raise ValueError("supply one finite optical result for each mesh level")
    # Distinct positive spacings define the refinement ratios in the power law.
    if not np.all(np.isfinite(h)) or np.any(h <= 0) or len(np.unique(h)) != len(h):
        raise ValueError("mesh spacings must be finite, positive and distinct")
    # With the order prescribed, two spacings still have to determine the continuum value and coefficient.
    if p is not None and (len(h) < 2 or not np.isfinite(p) or p <= 0):
        raise ValueError("a fixed positive finite order needs at least two levels")
    # sort the levels finest first.
    order = np.argsort(h)
    h, f = h[order], f[order]
    out = {"h": h.tolist(), "f": f.tolist()}
    # fewer than three levels cannot fit an order.
    if len(h) < 3 and p is None:
        # report the finest value, with its change from the next level when there is one.
        out.update(f0=float(f[0]), p=None, err=float(abs(f[0] - f[1])) if len(h) > 1 else None)
        # no extrapolation is possible.
        return out
    # fit the order from the three finest levels.
    if p is None:
        h1, h2, h3 = h[:3]
        f1, f2, f3 = f[:3]
        # solve (f3 - f2)/(f2 - f1) = (h3^p - h2^p)/(h2^p - h1^p) for p by bisection
        d21, d32 = f2 - f1, f3 - f2
        # A plateau leaves the order undetermined. A reversal contradicts a single nonconstant power law.
        if d21 == 0 or d32 == 0 or np.sign(d21) != np.sign(d32):
            # f0 is the finest value and err the larger of the two changes.
            out.update(f0=float(f1), p=None, err=float(max(abs(d21), abs(d32))), monotone=False)
            # Keep the measured changes as the error estimate when the order cannot be inferred.
            return out
        # the observed ratio of successive changes.
        ratio = d32 / d21
        lo, hi = 0.05, 12.0
        # no sign change means no order in [0.05, 12] fits.
        if physics_change_ratio_residual(lo, h1, h2, h3, ratio) * physics_change_ratio_residual(hi, h1, h2, h3, ratio) > 0:
            # f0 is the finest value and err the finest change.
            out.update(f0=float(f1), p=None, err=float(abs(d21)), monotone=True)
            # no order fits, so stop here.
            return out
        # 200 bisection steps on [lo, hi].
        for _ in range(200):
            # mid is the interval midpoint.
            mid = 0.5 * (lo + hi)
            # keep the half that still brackets the root.
            if physics_change_ratio_residual(lo, h1, h2, h3, ratio) * physics_change_ratio_residual(mid, h1, h2, h3, ratio) <= 0:
                hi = mid
            else:
                # the root lies in the upper half.
                lo = mid
        # the order is the final midpoint.
        p = 0.5 * (lo + hi)
        # C = (f2 - f1) / (h2^p - h1^p) and f0 = f1 - C h1^p.
        C = d21 / (h2 ** p - h1 ** p)
        f0 = f1 - C * h1 ** p
    else:
        # with a fixed order, the two finest levels are enough.
        h1, h2 = h[:2]
        f1, f2 = f[:2]
        # C = (f2 - f1) / (h2^p - h1^p) and f0 = f1 - C h1^p.
        C = (f2 - f1) / (h2 ** p - h1 ** p)
        f0 = f1 - C * h1 ** p
    # err is the distance of the finest value from the extrapolated f0.
    out.update(f0=float(f0), p=float(p), err=float(abs(f[0] - f0)), monotone=True)
    return out


# central difference with one Richardson step (h, h/2) — returns (derivative, error estimate).
def physics_central_difference(
    fun: Callable[[float], float],  # fun = f(x) (f units) - function to differentiate - type Callable[[float], float]
    x0: float,  # x0 = x_0 (x units) - point of the derivative - type float scalar
    h: float,  # h = h (x units) - full central-difference step - type float scalar
    *,
    richardson_steps: bool = True,  # richardson_steps = Richardson flag (1) - True adds the h/2 step and its extrapolation - type bool
) -> tuple[
    float,  # return[0] = df/dx (f units per x unit) - derivative estimate - type float scalar
    float,  # return[1] = err (f units per x unit) - error estimate, NaN without the Richardson step - type float scalar
]:
    # central difference (f(x0 + h) - f(x0 - h)) / (2 h).
    full_step = (fun(x0 + h) - fun(x0 - h)) / (2 * h)
    # without the Richardson step there is no error estimate.
    if not richardson_steps:
        return (
            full_step,
            float("nan"),
        )
    # the same difference with step h/2.
    half_step = (fun(x0 + h / 2) - fun(x0 - h / 2)) / h
    # second-order error cancels in D(h/2) + (D(h/2) - D(h)) / 3.
    extrapolated = half_step + (half_step - full_step) / 3.0
    # the error estimate is the change from the h/2 value.
    return (
        extrapolated,
        abs(extrapolated - half_step),
    )
