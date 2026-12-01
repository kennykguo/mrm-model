# Find the temperature at which absorbed light and temperature-dependent absorption agree.
from __future__ import annotations

import math

from numba import njit

from mrm.plant.selfheat import (
    STATUS_BOUND,
    STATUS_CONVERGED,
    STATUS_MAX_ITER,
    STATUS_NAN_GAIN,
)
from mrm.sim.tick.absorption import (
    eng_pabs,
)


# implicit self-heating step (copy)
# solve ring k's implicit temperature equation with the engine optics adapter.
# F(T) = T - t_other - g P_abs(T) = 0
# T and t_other are in K.
# t_other excludes this step's own absorbed power.
# g is the implicit self-heating gain (K/W).
# t_start (K) starts the search.
# NaN selects t_other, +inf selects the high bracket end, and -inf selects the low end.
# p_max (W) and d2p_max (W/K^2) bound absorbed power and its second temperature derivative.
# tol_k (K) bounds |F|.
# return (T, P_abs (W), dP_abs/dT (W/K), iterations, STATUS_*).
# a NaN g skips the solve and returns t_other with STATUS_NAN_GAIN.
# the arithmetic follows mrm.plant.selfheat.solver_ring_temperature, with direct calls to `eng_pabs`.
@njit(cache=True, _nrt=False)
def _solve_ring_eng(k, packed_f, packed_i, t_other, g, t_start, p_max, d2p_max, max_iter, tol_k):
    if g == 0.0:
        p, d = eng_pabs(t_other, k, packed_f, packed_i)
        return t_other, p, d, 0, STATUS_CONVERGED
    if g != g:                                # NaN gain - no bracket exists. counted as a failed solve by the caller
        p, d = eng_pabs(t_other, k, packed_f, packed_i)
        return t_other, p, d, 0, STATUS_NAN_GAIN
    # F(lo) = (lo - t_other) - g P(lo) <= 0 and F(hi) >= 0 for either sign of g when 0 <= P <= p_max
    lo = min(t_other, t_other + g * p_max)
    hi = max(t_other, t_other + g * p_max)
    t0 = t_start
    if t0 != t0:                              # NaN - start at the cold end. +-inf select the high/low end (below)
        t0 = t_other
    if t0 < lo:
        t0 = lo
    if t0 > hi:
        t0 = hi
    p0, d0 = eng_pabs(t0, k, packed_f, packed_i)
    f0 = t0 - t_other - g * p0
    if abs(f0) <= tol_k:
        return t0, p0, d0, 0, STATUS_CONVERGED
    sgn = 1.0 if f0 < 0.0 else -1.0          # the root lies in the direction sgn from t0
    near, f_near, p_near, d_near = t0, f0, p0, d0
    far = hi if sgn > 0.0 else lo
    f_far, p_far, d_far = 0.0, 0.0, 0.0
    have_far = False
    curv_k = abs(g) * d2p_max if d2p_max > 0.0 else 0.0
    used = 0
    for it in range(1, max_iter + 1):
        if (far - near) * sgn <= tol_k:
            break
        used = it
        fp = 1.0 - g * d_near                # F'(near). |F| decreases at this rate along sgn
        af = abs(f_near)
        cand = math.nan
        if curv_k > 0.0 and math.isfinite(fp):
            step = 2.0 * af / (fp + math.sqrt(fp * fp + 2.0 * curv_k * af))
            c = near + sgn * step
            if (far - c) * sgn > 0.0:
                cand = c
            elif not have_far:
                cand = far                    # the bracket end - F(far) has the root's sign by the p_max bound
            # if this reaches a known sign change, use the secant fallback below
        elif math.isfinite(fp) and fp > 0.0:
            c = near + sgn * af / fp
            if (c - near) * sgn > 0.0 and (far - c) * sgn > 0.0:
                cand = c
        if math.isnan(cand):
            # keep the secant before the midpoint. the two endpoint errors help pick a trial inside the bounds
            # when the slope is inaccurate. eng_pabs checks the absorbed power at either trial below.
            if have_far and f_far != f_near:
                c = near - f_near * (far - near) / (f_far - f_near)
                if (c - near) * sgn > 0.0 and (far - c) * sgn > 0.0:
                    cand = c
            if math.isnan(cand):
                cand = 0.5 * (near + far)
        pc, dc = eng_pabs(cand, k, packed_f, packed_i)
        fc = cand - t_other - g * pc
        if abs(fc) <= tol_k:
            return cand, pc, dc, it, STATUS_CONVERGED
        if fc * f_near > 0.0:
            near, f_near, p_near, d_near = cand, fc, pc, dc
        else:
            far, f_far, p_far, d_far = cand, fc, pc, dc
            have_far = True
    if (far - near) * sgn <= tol_k:
        if have_far:
            if abs(f_far) < abs(f_near):
                return far, p_far, d_far, used, STATUS_CONVERGED
            return near, p_near, d_near, used, STATUS_CONVERGED
        # no sign change met up to the bracket end - with a valid p_max, F(bracket end) has the root's sign or is 0 (then |F| <= tol_k returned above).
        # here P_abs exceeded p_max
        return near, p_near, d_near, used, STATUS_BOUND
    return near, p_near, d_near, used, STATUS_MAX_ITER
