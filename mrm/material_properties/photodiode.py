# Responsivity and temperature-dependent dark current in a germanium detector.
from __future__ import annotations

import numpy as np

from mrm.material_properties.source import (
    HC_EV_UM,
    K_B_EV,
    _as_array,
    _check_range,
    _coeffs,
    _corner_value,
    _float_or_array,
)


# germanium photodiode
# quantum-limited responsivity eta lam / (hc/q), A/W (derived) — 1.0566 A/W at 1310 nm and eta = 1.
# Lightmatter G25 — 0.88-1.04 A/W over 500 devices, 0.9 A/W printed worst case.
def ge_pd_responsivity_limit_a_per_w(lam_m, eta=1.0):
    return _float_or_array(_as_array(eta) * _as_array(lam_m) * 1e6 / HC_EV_UM)


# Ge PD responsivity at temperature T, A/W — r0 (1 + tc (T - T0)).
# at 1310 nm absorption is far above Ge's
# direct edge, so the model is constant (tc = 0) with an assumed +/-3 % over 0-105 C (tc within +/-3.75e-4 /K).
# no 1310 nm measurement was found (materials notes, section 10, 'Germanium photodiode at 1310 nm').
def ge_pd_responsivity_a_per_w(r0_a_per_w, t_k, t0_k=298.15, tc_per_k=0.0):
    return _float_or_array(_as_array(r0_a_per_w) * (1.0 + _as_array(tc_per_k) * (_as_array(t_k) - _as_array(t0_k))))


GE_PD_DARK_I0_A_RANGE = tuple(_coeffs("ge_pd_dark_current")["i_d0_a_range_25C"])


# dark-current activation energy, eV — nominal 0.37, range 0.35-0.38 (Colace 2008 x1.6 per 10 C, Koester 2006 x10 to 85 C. inferred), corner 'stress' = 0.5 eV (Balbi 2009, x1.9 per 10 C. verification log, row 23).
def ge_pd_dark_ea_ev(corner: str = "nominal") -> float:
    return _corner_value(_coeffs("ge_pd_dark_current")["ea_ev"], corner)


# compute photodiode current without incident light from an Arrhenius law.
# input - i0_a = I_0 (A) - dark current at the reference temperature
# input - t_k = T (K) - photodiode temperature
# input - t0_k = T_0 (K) - reference temperature
# input - ea_ev = E_a (eV) - activation energy, default 0.37 eV
# output - return = I_dark(T) (A)
# I_dark = I_0*exp[-(E_a/k_B)*(1/T-1/T_0)], with k_B in eV/K.
# the nominal law gives about 11.2 times the 25 C current at 85 C and 21 times at 105 C.
# source data cover 25-85 C - the 105 C result is an extrapolation.
def ge_pd_dark_current_a(i0_a, t_k, t0_k=298.15, ea_ev=None):
    activation_ev = ge_pd_dark_ea_ev() if ea_ev is None else ea_ev
    T, T0 = _as_array(t_k), _as_array(t0_k)
    _check_range("ge_pd_dark_current_a", T, 270.0, 380.0, "K")
    return _float_or_array(_as_array(i0_a) * np.exp(-_as_array(activation_ev) / K_B_EV * (1.0 / T - 1.0 / T0)))
