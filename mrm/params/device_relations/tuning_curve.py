# Translate a measured resonance shift into the required temperature rise and back.
from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike

# invert the temperature law to turn a wavelength shift in m into a rise in K.
# start at `t_base_k`.
# sensitivity is `s0 * (1 + beta*(T - T_ref))`.
# its integral gives `shift = b*x + a*x*x` for rise x, with `a = s0*beta/2` and `b = s0*(1 + beta*(T_base - T_ref))`.
# use `2*shift / (b + sqrt(b*b + 4*a*shift))` to avoid cancellation.
# reject an unreachable shift or nonpositive starting sensitivity.
# when the reference temperature is omitted, use the starting temperature.
def solver_ring_rise_from_shift(
    shift_m: ArrayLike,  # shift_m = shift (m) - desired wavelength displacement from the ring resonance at the starting temperature, scalar or array - type ArrayLike
    *,
    s0_m_per_k: ArrayLike,  # s0_m_per_k = s0 (m/K) - ring wavelength sensitivity at the reference temperature - type ArrayLike
    beta_per_k: ArrayLike = 0.0,  # beta_per_k = beta (1/K) - fractional linear change in wavelength sensitivity per kelvin - type ArrayLike
    t_ref_k: ArrayLike | None = None,  # t_ref_k = reference (K) - temperature where the sensitivity equals s0 or None to use the starting temperature - type ArrayLike | None
    t_base_k: ArrayLike,  # t_base_k = baseline (K) - starting ring temperature at zero applied disturbance - type ArrayLike
) -> (
    np.ndarray | np.float64  # return = rise (K) - temperature increase producing each wavelength displacement with the broadcast input shape - type np.ndarray | np.float64
):
    shift = np.asarray(shift_m, dtype=np.float64)
    # The initial ring temperature is the sensitivity reference whenever the calibration specifies no other reference.
    base_k = np.asarray(t_base_k, dtype=np.float64)
    # Use the starting temperature as the slope reference only when no separate measurement temperature was supplied.
    reference_k = base_k if t_ref_k is None else np.asarray(t_ref_k, dtype=np.float64)
    slope = np.asarray(s0_m_per_k, dtype=np.float64)
    curvature = np.asarray(beta_per_k, dtype=np.float64)
    # The coefficient b is the starting slope in m/K, including the temperature difference from the calibration point.
    b = slope * (1.0 + curvature * (base_k - reference_k))
    # The coefficient a is half the slope change per kelvin, in m/K², from integrating the linear sensitivity.
    a = 0.5 * slope * curvature
    # A physical temperature on the positive-slope branch requires a real root of the integrated quadratic law.
    discriminant = b * b + 4.0 * a * shift
    # Reject a missing root or a nonpositive initial sensitivity before selecting that branch.
    if not np.isfinite(shift).all() or not np.isfinite(discriminant).all() or np.any(discriminant < 0) or not np.isfinite(b).all() or np.any(b <= 0):
        # These values cannot produce the requested shift on the monotone branch of the calibrated law.
        raise ValueError("the resonance target is outside the range the model's s(T) can reach")
    # Rationalizing the positive-branch root gives 2*shift/(b+sqrt(discriminant)) and retains small shifts near the baseline.
    return 2.0 * shift / (b + np.sqrt(discriminant))


# integrate the same temperature sensitivity to map ring rise in K to shift in m.
def physics_shift_from_ring_rise(
    rise_k: ArrayLike,  # rise_k = rise (K) - ring temperature change from its starting temperature, scalar or array - type ArrayLike
    *,
    s0_m_per_k: ArrayLike,  # s0_m_per_k = s0 (m/K) - ring wavelength sensitivity at the reference temperature - type ArrayLike
    beta_per_k: ArrayLike = 0.0,  # beta_per_k = beta (1/K) - fractional linear change in wavelength sensitivity per kelvin - type ArrayLike
    t_ref_k: ArrayLike | None = None,  # t_ref_k = reference (K) - temperature where the sensitivity equals s0 or None to use the starting temperature - type ArrayLike | None
    t_base_k: ArrayLike,  # t_base_k = baseline (K) - starting ring temperature at zero applied disturbance - type ArrayLike
) -> (
    np.ndarray | np.float64  # return = shift (m) - wavelength displacement from each temperature increase with the broadcast input shape - type np.ndarray | np.float64
):
    # x is the rise in K from the initial ring temperature for each queried displacement.
    x = np.asarray(rise_k, dtype=np.float64)
    # Choosing the starting temperature as the default reference makes s0 the initial tuning slope in that case.
    base_k = np.asarray(t_base_k, dtype=np.float64)
    # The reference fixes where s0 was measured and can vary across manufactured devices.
    reference_k = base_k if t_ref_k is None else np.asarray(t_ref_k, dtype=np.float64)
    slope = np.asarray(s0_m_per_k, dtype=np.float64)
    curvature = np.asarray(beta_per_k, dtype=np.float64)
    # Integrating s(T) = s0[1+beta(T-Tref)] over x kelvin gives the initial-slope term times x plus s0*beta*x²/2 in metres.
    return slope * ((1.0 + curvature * (base_k - reference_k)) * x + 0.5 * curvature * x * x)
