# Free-carrier and nonlinear optical response of silicon.
from __future__ import annotations

from numpy.typing import ArrayLike

import numpy as np

from mrm.material_properties.source import (
    helper_material_array,
    validation_material_range,
    helper_material_coefficients,
    helper_material_corner,
    packing_material_value,
)

# free carriers
PLASMA_MODELS = {"nsm2011": "plasma_nsm2011", "soref1987": "plasma_soref1987"}


# the eight power-law coefficients (p, q, r, s, a, b, c, d) of a plasma-dispersion model at one band.
def helper_carrier_coefficients(
    model: str,  # model = fit (1) - published carrier coefficient set in the offline comparison - type str scalar
    band_um: float,  # band_um = band (um) - reference wavelength of the published carrier fit - type float scalar
) -> (
    tuple[float, ...]  # return = coefficients (fit units) - coefficient and exponent pairs for electron index, hole index, electron loss and hole loss - type tuple[float, ...]
):
    # Each fit has its own measured bands and exponent convention.
    if model not in PLASMA_MODELS:
        # An unknown paper supplies no coefficients for the calculation.
        raise ValueError(f"model must be one of {sorted(PLASMA_MODELS)}")
    bands = helper_material_coefficients(PLASMA_MODELS[model])
    key = f"{band_um:g}"
    # The two papers published discrete wavelength rows. Interpolation between rows has no calibration.
    if key not in bands:
        # List the actual bands available for this fit.
        raise ValueError(f"{model}: band_um must be one of {sorted(bands)} (got {band_um})")
    fit = bands[key]
    # Both papers give the same four power laws in different notation. Keep electron then hole coefficients for index, then loss.
    keys = ("p", "q", "r", "s", "a", "b", "c", "d") if model == "nsm2011" else ("pe", "qe", "ph", "sh", "ae", "be", "ah", "bh")
    return tuple(fit[key] for key in keys)


# free-carrier index change and absorption, returns `(delta_n, delta_alpha_per_m)`.
# delta_n = -(p Ne^q + r Nh^s), delta_alpha = a Ne^b + c Nh^d (alpha is the intensity absorption coefficient), with Ne, Nh the free electron and hole densities in cm^-3 relative to intrinsic silicon (>= 0).
# `nsm2011` (default) — Nedeljkovic, Soref, Mashanovich, IEEE Photon.
# J. 3, 1171 (2011), 1.3 um row (printed. transcribed from Tidy3D 2.12.0 - the primary PDF was not opened).
# `band_um=1.55` selects the 1.55 um row.
# `soref1987` — Soref & Bennett, IEEE JQE 23, 123 (1987), 1.3 um — delta_n = -(6.2e-22 Ne + 6.0e-18 Nh^0.8), delta_alpha = 6.0e-18 Ne + 4.0e-18 Nh /cm (printed).
# Valid ~1e17-1e20 cm^-3 at 300 K (the 1.3 um row is used for the whole O band, 1.26-1.36 um).
# below 1e17 the power laws are extrapolations (a warning is issued for 0 < N < 1e17 when `warn`).
# at 1e18 each NSM gives a 10 % smaller |delta_n| and a 13 % smaller delta_alpha than SB.
# for a depletion junction use `plasma_dispersion_change` on absolute densities, not a signed power of the change.
def physics_carrier_index_and_loss(
    ne_per_cm3: ArrayLike,  # ne_per_cm3 = electrons (1/cm³) - absolute free electron density, broadcast over the supplied physical conditions - type ArrayLike
    nh_per_cm3: ArrayLike,  # nh_per_cm3 = holes (1/cm³) - absolute free hole density, broadcast over the supplied physical conditions - type ArrayLike
    *,
    band_um: float = 1.3,  # band_um = band (um) - reference wavelength of the published carrier fit - type float scalar
    warn: bool = True,  # warn = report (1) - issue a range warning for a carrier density outside the measured interval - type bool scalar
) -> tuple[
    float | np.ndarray,  # return[0] = index shift (1) - carrier-induced change in the phase refractive index, broadcast over the supplied physical conditions - type float | np.ndarray
    float | np.ndarray,  # return[1] = attenuation (1/m) - carrier-induced change in the optical power attenuation coefficient, broadcast over the supplied physical conditions - type float | np.ndarray
]:
    # Use the 2011 coefficients for the operating model at the selected physical wavelength.
    return physics_carrier_response_for_fit(ne_per_cm3, nh_per_cm3, "nsm2011", band_um, warn)


# Apply a published set of electron and hole power laws, shared with the offline Soref and Bennett comparison.
def physics_carrier_response_for_fit(
    ne_per_cm3: ArrayLike,  # ne_per_cm3 = electrons (1/cm³) - absolute free electron density, broadcast over the supplied physical conditions - type ArrayLike
    nh_per_cm3: ArrayLike,  # nh_per_cm3 = holes (1/cm³) - absolute free hole density, broadcast over the supplied physical conditions - type ArrayLike
    model: str,  # model = fit (1) - published carrier coefficient set in the offline comparison - type str scalar
    band_um: float = 1.3,  # band_um = band (um) - reference wavelength of the published carrier fit - type float scalar
    warn: bool = True,  # warn = report (1) - issue a range warning for a carrier density outside the measured interval - type bool scalar
) -> tuple[
    float | np.ndarray,  # return[0] = index shift (1) - carrier-induced change in the phase refractive index, broadcast over the supplied physical conditions - type float | np.ndarray
    float | np.ndarray,  # return[1] = attenuation (1/m) - carrier-induced change in the optical power attenuation coefficient, broadcast over the supplied physical conditions - type float | np.ndarray
]:
    electrons, holes = helper_material_array(ne_per_cm3), helper_material_array(nh_per_cm3)
    # The fractional powers require finite absolute densities at both carrier types.
    if not np.all(np.isfinite(electrons)) or not np.all(np.isfinite(holes)) or np.any(electrons < 0) or np.any(holes < 0):
        # For depletion, evaluate the two positive-density states first and subtract their responses.
        raise ValueError("carrier densities must be finite and >= 0 (use plasma_dispersion_change for a depletion change)")
    # A source comparison can request quiet output when it already reports the measured range beside the fit.
    if warn:
        positive_densities = np.concatenate([np.ravel(electrons[electrons > 0]), np.ravel(holes[holes > 0])])
        validation_material_range(f"plasma_dispersion[{model}]", positive_densities, 1e17, 1e20, "cm^-3")
    (electron_index_weight, electron_index_power, hole_index_weight, hole_index_power,
     electron_loss_weight, electron_loss_power, hole_loss_weight, hole_loss_power) = helper_carrier_coefficients(model, band_um)
    # Free electrons and holes each lower the silicon phase index according to their fitted powers.
    index_change = -(electron_index_weight * electrons**electron_index_power + hole_index_weight * holes**hole_index_power)
    # Add the two carrier contributions to optical power loss in the source's inverse centimetres.
    absorption_per_cm = electron_loss_weight * electrons**electron_loss_power + hole_loss_weight * holes**hole_loss_power
    # A metre contains 100 cm, so the numerical attenuation per metre is 100 times that per cm.
    return (
        packing_material_value(index_change),
        packing_material_value(absorption_per_cm * 100.0),
    )


# change of (delta_n, delta_alpha_per_m) when the free-carrier densities go from state 0 to state 1.
# f(N1) - f(N0) on absolute densities — the physically consistent use of the power-law fits for a depletion modulator.
# Removing carriers (reverse bias) gives a positive index change (red shift) and a negative loss change.
def physics_carrier_index_and_loss_change(
    ne0_per_cm3: ArrayLike,  # ne0_per_cm3 = before (1/cm³) - electron density at the reference bias, broadcast over the supplied physical conditions - type ArrayLike
    nh0_per_cm3: ArrayLike,  # nh0_per_cm3 = before (1/cm³) - hole density at the reference bias, broadcast over the supplied physical conditions - type ArrayLike
    ne1_per_cm3: ArrayLike,  # ne1_per_cm3 = after (1/cm³) - electron density at the new bias, broadcast over the supplied physical conditions - type ArrayLike
    nh1_per_cm3: ArrayLike,  # nh1_per_cm3 = after (1/cm³) - hole density at the new bias, broadcast over the supplied physical conditions - type ArrayLike
    *,
    band_um: float = 1.3,  # band_um = band (um) - reference wavelength of the published carrier fit - type float scalar
) -> tuple[
    float | np.ndarray,  # return[0] = index shift (1) - carrier-induced change in the phase refractive index, broadcast over the supplied physical conditions - type float | np.ndarray
    float | np.ndarray,  # return[1] = attenuation (1/m) - carrier-induced change in the optical power attenuation coefficient, broadcast over the supplied physical conditions - type float | np.ndarray
]:
    n1, a1 = physics_carrier_index_and_loss(ne1_per_cm3, nh1_per_cm3, band_um=band_um, warn=False)
    n0, a0 = physics_carrier_index_and_loss(ne0_per_cm3, nh0_per_cm3, band_um=band_um, warn=False)
    # Subtract the full electron-and-hole response at the reference state from that at the new bias.
    return (
        packing_material_value(helper_material_array(n1) - helper_material_array(n0)),
        packing_material_value(helper_material_array(a1) - helper_material_array(a0)),
    )


# small-signal coefficients at (Ne, Nh) (derived, analytic) — `dn_dne_cm3`, `dn_dnh_cm3` (cm^3) and the absorption cross sections `sigma_e_cm2`, `sigma_h_cm2` (cm^2).
# NSM 1.3 um at 1e18 — sigma_e 5.66e-18, sigma_h 4.44e-18 cm^2, dn/dNe -5.88e-22, dn/dNh -1.12e-21 cm^3.
# Densities must be > 0.
def physics_carrier_sensitivities(
    ne_per_cm3: ArrayLike,  # ne_per_cm3 = electrons (1/cm³) - absolute free electron density, broadcast over the supplied physical conditions - type ArrayLike
    nh_per_cm3: ArrayLike,  # nh_per_cm3 = holes (1/cm³) - absolute free hole density, broadcast over the supplied physical conditions - type ArrayLike
    *,
    band_um: float = 1.3,  # band_um = band (um) - reference wavelength of the published carrier fit - type float scalar
) -> (
    dict  # return = derivatives (cm³ and cm²) - index derivative and absorption cross section for electrons and holes at the given operating point - type dict
):
    # The working sensitivity must be the derivative of the same 2011 fit that supplies the optical response.
    return physics_carrier_slopes_for_fit(ne_per_cm3, nh_per_cm3, "nsm2011", band_um)


# Differentiate a published pair of index and absorption power laws at the supplied absolute carrier densities.
def physics_carrier_slopes_for_fit(
    ne_per_cm3: ArrayLike,  # ne_per_cm3 = electrons (1/cm³) - absolute free electron density, broadcast over the supplied physical conditions - type ArrayLike
    nh_per_cm3: ArrayLike,  # nh_per_cm3 = holes (1/cm³) - absolute free hole density, broadcast over the supplied physical conditions - type ArrayLike
    model: str,  # model = fit (1) - published carrier coefficient set in the offline comparison - type str scalar
    band_um: float = 1.3,  # band_um = band (um) - reference wavelength of the published carrier fit - type float scalar
) -> (
    dict  # return = derivatives (cm³ and cm²) - index derivative and absorption cross section for electrons and holes at the given operating point - type dict
):
    electrons, holes = helper_material_array(ne_per_cm3), helper_material_array(nh_per_cm3)
    # A fractional power can have an infinite derivative at zero even when the optical change itself vanishes.
    if not np.all(np.isfinite(electrons)) or not np.all(np.isfinite(holes)) or np.any(electrons <= 0) or np.any(holes <= 0):
        # A finite small-signal coefficient therefore requires an interior operating density for both species.
        raise ValueError("densities must be finite and > 0 for the derivatives")
    (electron_index_weight, electron_index_power, hole_index_weight, hole_index_power,
     electron_loss_weight, electron_loss_power, hole_loss_weight, hole_loss_power) = helper_carrier_coefficients(model, band_um)
    # At fixed density of the other carrier, differentiating weight*density^power gives weight*power*density^(power-1).
    return {"dn_dne_cm3": packing_material_value(-electron_index_weight * electron_index_power * electrons ** (electron_index_power - 1)),
            "dn_dnh_cm3": packing_material_value(-hole_index_weight * hole_index_power * holes ** (hole_index_power - 1)),
            "sigma_e_cm2": packing_material_value(electron_loss_weight * electron_loss_power * electrons ** (electron_loss_power - 1)),
            "sigma_h_cm2": packing_material_value(hole_loss_weight * hole_loss_power * holes ** (hole_loss_power - 1))}


# multiplicative temperature factor 1 + c (T - 300 K) for the per-carrier plasma effect (ASSUMED, materials notes, section 7, 'Free-carrier plasma dispersion at 1.3 um').
# no measurement exists at 1.3 um above 300 K.
# Drude trend (Riffe 2002, trend only) — |delta_n| per carrier -0.02 to -0.05 %/K (nominal -0.035 %/K), delta_alpha +0.1 to +0.3 %/K (nominal +0.2 %/K).
# corner = nominal | low |
# high (low/high = the ends of the coefficient range).
# the larger junction temperature effect is V_bi(T).
def physics_carrier_temperature_factor(
    t_k: ArrayLike,  # t_k = temperature (K) - absolute material temperature, broadcast over the supplied physical conditions - type ArrayLike
    quantity: str = 'dn',  # quantity = effect (1) - dn for index change or dalpha for optical attenuation - type str scalar
    corner: str = 'nominal',  # corner = corner (1) - nominal value or an uncertainty endpoint listed in the source record - type str scalar
) -> (
    float | np.ndarray  # return = factor (1) - relative plasma effect compared with the 300 K fit, broadcast over the supplied physical conditions - type float | np.ndarray
):
    coefficients = helper_material_coefficients("plasma_temperature")
    # Temperature can move the index and the absorption in opposite directions.
    if quantity not in ("dn", "dalpha"):
        # Each effect has its own measured or assumed slope.
        raise ValueError("quantity must be 'dn' or 'dalpha'")
    temperature_k = helper_material_array(t_k)
    # Multiply the temperature offset from the reference experiment by the chosen fractional slope and add the unit reference factor.
    return packing_material_value(1.0 + helper_material_corner(coefficients[quantity], corner) * (temperature_k - coefficients["t_ref_k"]))


# two-photon absorption coefficient of Si near 1310 nm, m/W — nominal 0.9 cm/GW = 9e-12 m/W (inferred central), range 0.5-2.0 cm/GW (Lin 2007 — 0.57 +/- 0.17 at 1315 nm. Bristow 2007 — 2.1 +/- 0.4 at 1220 nm. factor-3 group disagreement, not resolved).
# the plant has no TPA — this value documents the bound that shows TPA is negligible (tests/verification/test_engine_physics.py, test_nonlinear_bounds, checks that bound with its own values).
def physics_two_photon_absorption(
    corner: str = 'nominal',  # corner = corner (1) - nominal value or an uncertainty endpoint listed in the source record - type str scalar
) -> (
    float  # return = coefficient (m/W) - two-photon optical loss per unit intensity near 1310 nm - type float scalar
):
    # Select the measured or inferred two-photon loss bound for this uncertainty corner.
    return helper_material_corner(helper_material_coefficients("tpa_beta"), corner)


# kerr index of Si near 1310 nm, m^2/W — nominal 4e-14 cm^2/W = 4e-18 m^2/W, range 3-6e-14 cm^2/W (Bristow 2007, Dinu 2003, inferred).
# the plant has no Kerr effect — this value documents the bound that shows the Kerr effect is negligible (tests/verification/test_engine_physics.py, test_nonlinear_bounds, checks that bound with its own values).
def physics_kerr_index(
    corner: str = 'nominal',  # corner = corner (1) - nominal value or an uncertainty endpoint listed in the source record - type str scalar
) -> (
    float  # return = coefficient (m²/W) - intensity-dependent silicon index coefficient - type float scalar
):
    # Select the cited Kerr coefficient for use in the optical nonlinearity bound.
    return helper_material_corner(helper_material_coefficients("kerr_n2"), corner)
