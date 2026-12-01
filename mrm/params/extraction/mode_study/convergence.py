# Estimate a limiting value and discretization error from a sequence of meshes.
from __future__ import annotations

from typing import Callable, Sequence

import numpy as np


# richardson extrapolation of f(h) = f0 + C h^p from the three finest levels (or from two, with a fixed p).
# returns f0, the order p, the error estimate of the finest value err = |f_finest - f0| and the full table.
# when the changes are not monotone, f0 is the finest value and err the larger of the two changes between the three finest levels.
# when no order p in [0.05, 12] fits, f0 is the finest value and err the finest change.
def validation_richardson_extrapolation(
    h: Sequence[float],
    f: Sequence[float],
    p: float | None = None,
) -> dict:
    h = np.asarray(h, float)
    f = np.asarray(f, float)
    order = np.argsort(h)
    h, f = h[order], f[order]
    out = {"h": h.tolist(), "f": f.tolist()}
    if len(h) < 3 and p is None:
        out.update(f0=float(f[0]), p=None, err=float(abs(f[0] - f[1])) if len(h) > 1 else None)
        return out
    if p is None:
        h1, h2, h3 = h[:3]
        f1, f2, f3 = f[:3]
        # solve (f3 - f2)/(f2 - f1) = (h3^p - h2^p)/(h2^p - h1^p) for p by bisection
        d21, d32 = f2 - f1, f3 - f2
        if d21 == 0 or d32 == 0 or np.sign(d21) != np.sign(d32):
            out.update(f0=float(f1), p=None, err=float(max(abs(d21), abs(d32))), monotone=False)
            return out
        ratio = d32 / d21
        g = lambda pp: (h3 ** pp - h2 ** pp) / (h2 ** pp - h1 ** pp) - ratio
        lo, hi = 0.05, 12.0
        if g(lo) * g(hi) > 0:
            out.update(f0=float(f1), p=None, err=float(abs(d21)), monotone=True)
            return out
        for _ in range(200):
            mid = 0.5 * (lo + hi)
            if g(lo) * g(mid) <= 0:
                hi = mid
            else:
                lo = mid
        p = 0.5 * (lo + hi)
        C = d21 / (h2 ** p - h1 ** p)
        f0 = f1 - C * h1 ** p
    else:
        h1, h2 = h[:2]
        f1, f2 = f[:2]
        C = (f2 - f1) / (h2 ** p - h1 ** p)
        f0 = f1 - C * h1 ** p
    out.update(f0=float(f0), p=float(p), err=float(abs(f[0] - f0)), monotone=True)
    return out


# central difference with one Richardson step (h, h/2) — returns (derivative, error estimate).
def physics_central_difference(
    fun: Callable[[float], float],
    x0: float,
    h: float,
    *,
    richardson_steps: bool = True,
) -> tuple:
    full_step = (fun(x0 + h) - fun(x0 - h)) / (2 * h)
    if not richardson_steps:
        return (
            full_step,
            float("nan"),
        )
    half_step = (fun(x0 + h / 2) - fun(x0 - h / 2)) / h
    extrapolated = half_step + (half_step - full_step) / 3.0
    return (
        extrapolated,
        abs(extrapolated - half_step),
    )
