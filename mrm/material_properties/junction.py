# Carrier density, doping, mobility and the resistance of a silicon heater.
from __future__ import annotations

from numpy.typing import ArrayLike

import numpy as np

from mrm.material_properties.source import (
    K_B_EV,
    helper_material_array,
    validation_material_range,
    helper_material_coefficients,
    helper_material_corner,
    packing_material_value,
    io_material_data,
)
from mrm.units import Q_E


# junction physics
# Si band gap, eV — Varshni form 1.170 - 4.73e-4 T^2/(T + 636) (Thurmond 1975, printed), 0-1000 K, +/-2 meV.
# 1.1312 / 1.1245 / 1.1042 / 1.0969 eV at 273 / 300 / 375 / 400 K.
def physics_silicon_band_gap(
    t_k: ArrayLike,  # t_k = temperature (K) - absolute material temperature, broadcast over the supplied physical conditions - type ArrayLike
) -> (
    float | np.ndarray  # return = gap (eV) - silicon conduction to valence band energy separation, broadcast over the supplied physical conditions - type float | np.ndarray
):
    coefficients = helper_material_coefficients("si_bandgap")
    temperature_k = helper_material_array(t_k)
    # The Varshni fit subtracts temperature-dependent gap narrowing from the zero-kelvin silicon band gap.
    return packing_material_value(coefficients["eg0"] - coefficients["a"] * temperature_k**2 / (temperature_k + coefficients["b"]))


# Si intrinsic density, cm^-3 — 5.29e19 (T/300)^2.54 exp(-6726/T) (Misiakos & Tsamakis 1993, printed), 78-340 K, 9.70e9 +/- 1 % at 300 K.
# 1.51e12 at 375 K and 5.47e12 at 400 K are extrapolations.
def physics_intrinsic_carrier_density(
    t_k: ArrayLike,  # t_k = temperature (K) - absolute material temperature, broadcast over the supplied physical conditions - type ArrayLike
) -> (
    float | np.ndarray  # return = density (1/cm³) - equilibrium density of each carrier species in intrinsic silicon, broadcast over the supplied physical conditions - type float | np.ndarray
):
    coefficients = helper_material_coefficients("si_intrinsic_density")
    temperature_k = helper_material_array(t_k)
    validation_material_range("ni_si_per_cm3", temperature_k, 78.0, 340.0, "K")   # 340-400 K - extrapolation used by the materials notes
    # The temperature power accounts for available states and the exponential for thermal generation across the gap.
    return packing_material_value(coefficients["A"] * (temperature_k / 300.0) ** coefficients["m"] * np.exp(-coefficients["B"] / temperature_k))


# built-in voltage of an abrupt PN junction, V — (kT/q) ln(Na Nd / n_i(T)^2) (derived. full ionization, no band-gap narrowing, which lowers it by a few tens of mV at ~1e18).
# 1e18/1e18 — 0.984 / 0.954 / 0.866 / 0.835 V at 273 / 300 / 375 / 400 K.
# 5e17/5e17 — 0.918 V at 300 K.
def physics_junction_builtin_voltage(
    na_per_cm3: ArrayLike,  # na_per_cm3 = acceptors (1/cm³) - ionized acceptor dopant concentration, broadcast over the supplied physical conditions - type ArrayLike
    nd_per_cm3: ArrayLike,  # nd_per_cm3 = donors (1/cm³) - ionized donor dopant concentration, broadcast over the supplied physical conditions - type ArrayLike
    t_k: ArrayLike,  # t_k = temperature (K) - absolute material temperature, broadcast over the supplied physical conditions - type ArrayLike
) -> (
    float | np.ndarray  # return = voltage (V) - built-in electrostatic barrier of the unbiased abrupt junction, broadcast over the supplied physical conditions - type float | np.ndarray
):
    temperature_k = helper_material_array(t_k)
    # At equilibrium the barrier equals thermal voltage times log(acceptors*donors/intrinsic_density²).
    return packing_material_value(K_B_EV * temperature_k * np.log(helper_material_array(na_per_cm3) * helper_material_array(nd_per_cm3)
                                               / helper_material_array(physics_intrinsic_carrier_density(temperature_k)) ** 2))


# dV_bi/dT, V/K (analytic) — V_bi/T - 2 k (m + B/T) with the Misiakos n_i law.
# -1.12e-3 V/K at 300 K and -1.22e-3 V/K at 375 K for 1e18/1e18 (derived).
def physics_builtin_voltage_slope(
    na_per_cm3: ArrayLike,  # na_per_cm3 = acceptors (1/cm³) - ionized acceptor dopant concentration, broadcast over the supplied physical conditions - type ArrayLike
    nd_per_cm3: ArrayLike,  # nd_per_cm3 = donors (1/cm³) - ionized donor dopant concentration, broadcast over the supplied physical conditions - type ArrayLike
    t_k: ArrayLike,  # t_k = temperature (K) - absolute material temperature, broadcast over the supplied physical conditions - type ArrayLike
) -> (
    float | np.ndarray  # return = slope (V/K) - temperature derivative of built-in potential at fixed ionized acceptor and donor density, broadcast over the supplied physical conditions - type float | np.ndarray
):
    coefficients = helper_material_coefficients("si_intrinsic_density")
    temperature_k = helper_material_array(t_k)
    # At fixed doping, differentiate the thermal voltage and both intrinsic-density factors inside the logarithm.
    return packing_material_value(helper_material_array(physics_junction_builtin_voltage(na_per_cm3, nd_per_cm3,
        temperature_k)) / temperature_k - 2.0 * K_B_EV * (coefficients["m"] + coefficients["B"] / temperature_k))


# heaters
# carrier mobility in doped Si, cm^2/(V s) — Arora, Hauser, Roulston, IEEE TED 29, 292 (1982) (coefficients via TCAD documentation, printed there), 250-500 K, 1e13-1e20 cm^-3 (weak above 1e19).
def physics_arora_mobility(
    n_per_cm3: ArrayLike,  # n_per_cm3 = density (1/cm³) - ionized dopant concentration, broadcast over the supplied physical conditions - type ArrayLike
    t_k: ArrayLike,  # t_k = temperature (K) - absolute material temperature, broadcast over the supplied physical conditions - type ArrayLike
    carrier: str = 'n',  # carrier = carrier (1) - n for electrons or p for holes - type str scalar
) -> (
    float | np.ndarray  # return = mobility (cm²/(V s)) - carrier drift speed per electric field, broadcast over the supplied physical conditions - type float | np.ndarray
):
    # The transport calculation returns mobility first and its derivative second. Drift needs the mobility itself.
    return packing_material_value(physics_arora_transport(n_per_cm3, t_k, carrier)[0])


# Evaluate the Arora mobility and its temperature derivative at the same fixed ionized dopant density.
def physics_arora_transport(
    n_per_cm3: ArrayLike,  # n_per_cm3 = density (1/cm³) - ionized dopant concentration, broadcast over the supplied physical conditions - type ArrayLike
    t_k: ArrayLike,  # t_k = temperature (K) - absolute material temperature, broadcast over the supplied physical conditions - type ArrayLike
    carrier: str,  # carrier = carrier (1) - n for electrons or p for holes - type str scalar
) -> tuple[
    float | np.ndarray,  # return[0] = mobility (cm²/(V s)) - carrier drift speed per electric field, broadcast over the supplied physical conditions - type float | np.ndarray
    float | np.ndarray,  # return[1] = slope (cm²/(V s K)) - temperature derivative of mobility at fixed ionized density, broadcast over the supplied physical conditions - type float | np.ndarray
]:
    # Electrons and holes have different scattering rates in the mobility fit.
    if carrier not in ("n", "p"):
        # Each carrier label must select a published coefficient set.
        raise ValueError("carrier must be 'n' for electrons or 'p' for holes")
    # Use the coefficients fitted for the specified ionized dopant carrier.
    coefficients = helper_material_coefficients("doped_si_mobility")["arora_" + carrier]
    density, temperature = helper_material_array(n_per_cm3), helper_material_array(t_k)
    # Both the density power and its logarithmic derivative require positive density and temperature.
    if np.any(density <= 0) or np.any(temperature <= 0):
        # Invalid inputs cannot define the scattering term or a finite temperature derivative.
        raise ValueError("Arora transport needs positive dopant densities and absolute temperatures")
    validation_material_range("Arora mobility", temperature, 250.0, 500.0, "K")
    validation_material_range("Arora mobility", density, 1e13, 1e20, "cm^-3")
    # Arora's minimum mobility, reference density and exponent use temperature relative to 300 K.
    temperature_ratio = temperature / 300.0
    # The empirical scattering exponent itself changes with temperature.
    exponent = coefficients["alpha0"] * temperature_ratio ** coefficients["alpha_exp"]
    # Normalize the dopant density by the temperature-dependent density at which mobility begins to fall.
    density_ratio = density / (coefficients["Nref"] * temperature_ratio ** coefficients["Nref_exp"])
    # Raising the density ratio to this exponent sets the weight of ionized impurity scattering.
    scattering = density_ratio ** exponent
    # At high density the mobility approaches this temperature-dependent floor.
    floor_mobility = coefficients["mu_min"] * temperature_ratio ** coefficients["mu_min_exp"]
    # Impurity scattering reduces the excess over the floor by a factor of one plus the scattering weight.
    excess_mobility = coefficients["mu0_prefactor"] * temperature ** coefficients["mu0_T_exp"] / (1.0 + scattering)
    # At fixed density both the exponent and the reference density of the scattering term vary with temperature.
    scattering_log_slope = exponent * (coefficients["alpha_exp"] * np.log(density_ratio) - coefficients["Nref_exp"])
    # In logarithmic derivatives the reducing denominator contributes its fractional scattering weight with a minus sign.
    excess_log_slope = coefficients["mu0_T_exp"] - scattering / (1.0 + scattering) * scattering_log_slope
    # The derivative of each mobility contribution is its value times its logarithmic slope divided by temperature.
    mobility_slope = (floor_mobility * coefficients["mu_min_exp"] + excess_mobility * excess_log_slope) / temperature
    # Total mobility is the sum of the floor and the remaining mobile contribution.
    return (
        floor_mobility + excess_mobility,
        mobility_slope,
    )


# carrier mobility at 300 K, cm^2/(V s) — Masetti, Severi, Solmi, IEEE TED 30, 764 (1983).
# n = phosphorus, p = boron (printed coefficients via TCAD documentation).
def physics_masetti_mobility(
    n_per_cm3: ArrayLike,  # n_per_cm3 = density (1/cm³) - ionized dopant concentration, broadcast over the supplied physical conditions - type ArrayLike
    carrier: str = 'n',  # carrier = carrier (1) - n for electrons or p for holes - type str scalar
) -> (
    float | np.ndarray  # return = mobility (cm²/(V s)) - carrier drift speed per electric field, broadcast over the supplied physical conditions - type float | np.ndarray
):
    # Masetti measured different mobility curves for phosphorus and boron doping.
    if carrier not in ("n", "p"):
        # The fit needs the carrier species to choose a measured curve.
        raise ValueError("carrier must be 'n' or 'p'")
    # Look up the room-temperature coefficients for the specified dopant.
    coefficients = helper_material_coefficients("doped_si_mobility")["masetti_" + carrier]
    density = helper_material_array(n_per_cm3)
    # Inverse-density terms and nonintegral powers require finite positive ionized density.
    if np.any(density <= 0) or not np.all(np.isfinite(density)):
        # Zero density is outside this doped-material fit.
        raise ValueError("Masetti mobility needs positive finite dopant densities")
    # The fitted high-density and low-density terms describe the measured rolloff in carrier mobility at 300 K.
    return packing_material_value(coefficients["mu_min1"] * np.exp(-coefficients["Pc"] / density)
                           + (coefficients["mu_max"] - coefficients["mu_min2"]) / (1.0 + (density / coefficients["Cr"]) ** coefficients["alpha"])
                           - coefficients["mu1"] / (1.0 + (coefficients["Cs"] / density) ** coefficients["beta"]))


# resistivity of doped single-crystal Si, ohm m — 1/(q N mu), full ionization (derived).
# Arora supplies a temperature-dependent mobility for the operating heater.
# n 1e19 — 5.47e-5 ohm m (Arora).
# Reference table at 23 C — n 2.3e-4 / 5.5e-5 / 7.8e-6, p 4.5e-4 / 8.5e-5 / 1.2e-5 ohm m at 1e18 / 1e19 / 1e20 (printed).
def physics_doped_silicon_resistivity(
    n_per_cm3: ArrayLike,  # n_per_cm3 = density (1/cm³) - ionized dopant concentration, broadcast over the supplied physical conditions - type ArrayLike
    t_k: ArrayLike = 300.0,  # t_k = temperature (K) - absolute material temperature, broadcast over the supplied physical conditions - type ArrayLike
    carrier: str = 'n',  # carrier = carrier (1) - n for electrons or p for holes - type str scalar
) -> (
    float | np.ndarray  # return = resistivity (ohm m) - resistivity of fully ionized silicon at the specified doping, broadcast over the supplied physical conditions - type float | np.ndarray
):
    density = helper_material_array(n_per_cm3)
    mobility = helper_material_array(physics_arora_mobility(density, t_k, carrier))
    # Charge times density times mobility gives S/cm. Invert it and convert ohm cm to ohm m.
    return packing_material_value(1e-2 / (Q_E * density * mobility))


# TCR of doped Si, 1/K — (1/rho) drho/dT with Arora mobility, full ionization (analytic derivative at fixed dopant density).
# 300 K — n 1e18 1.26e-3, n 1e19 1.25e-3, n 1e20 1.75e-3. 375 K — 1.52e-3 / 1.06e-3 / 1.39e-3.
# +/-50 % — incomplete ionization at 1e17-1e18 lowers it.
# Arora is weak above 1e19.
def physics_doped_silicon_resistance_slope(
    n_per_cm3: ArrayLike,  # n_per_cm3 = density (1/cm³) - ionized dopant concentration, broadcast over the supplied physical conditions - type ArrayLike
    t_k: ArrayLike = 300.0,  # t_k = temperature (K) - absolute material temperature, broadcast over the supplied physical conditions - type ArrayLike
    carrier: str = 'n',  # carrier = carrier (1) - n for electrons or p for holes - type str scalar
) -> (
    float | np.ndarray  # return = coefficient (1/K) - fractional resistivity change per kelvin at fixed ionized density, broadcast over the supplied physical conditions - type float | np.ndarray
):
    mobility, slope = physics_arora_transport(n_per_cm3, t_k, carrier)
    # At fixed ionized density resistivity is proportional to 1/mobility, so d(log resistivity)/dT = -mobility_slope/mobility.
    return packing_material_value(-slope / mobility)


HEATER_FAMILIES = tuple(k for k in helper_material_coefficients("heater_tcr_family") if isinstance(helper_material_coefficients("heater_tcr_family")[k], dict))
# Heater materials with a TCR entry - doped_si, tin, silicide, w, cu.
HEATER_ROM_FAMILY_MAP = dict(io_material_data()["heater_tcr_family"]["rom_family_map"])


# heater TCR, 1/K, tied to the heater family (materials notes, section 9, 'Heater materials').
# doped_si 1.4e-3 (1.0-1.8e-3, derived from Arora).
# tin 0.5e-3 (0.487-0.55e-3, printed. low-stress films can be nonlinear and change sign).
# silicide 3.0e-3 (2-4e-3, assumed, no source).
# w 4.5e-3 (2.0-4.6e-3. bulk 4.5e-3, thin-film value set by deposition).
# cu 3.9e-3 (assumed).
# `family` may also be a thermal-ROM family name (`HEATER_ROM_FAMILY_MAP`).
# the textbook's LIGHTMATTER_2025 fit is 1e-3 /K, the low end of doped Si.
def physics_heater_temperature_coefficient(
    family: str,  # family = family (1) - heater material or measured thermal-response family - type str scalar
    corner: str = 'nominal',  # corner = corner (1) - nominal value or an uncertainty endpoint listed in the source record - type str scalar
) -> (
    float  # return = coefficient (1/K) - fractional resistance rise per kelvin for the heater material - type float scalar
):
    fam = HEATER_ROM_FAMILY_MAP.get(family, family)
    coefficients = helper_material_coefficients("heater_tcr_family")
    # Heater geometry may identify a material family through the lookup above.
    if fam not in HEATER_FAMILIES:
        # Report the available families when the device has no matching resistance measurement.
        raise ValueError(f"family must be one of {HEATER_FAMILIES} or {tuple(HEATER_ROM_FAMILY_MAP)}")
    return helper_material_corner(coefficients[fam], corner)


# r(T)/R(T0) = 1 + TCR (T - T0) — the linear law the TCR values above are defined for.
def physics_heater_resistance_ratio(
    t_k: ArrayLike,  # t_k = temperature (K) - absolute material temperature, broadcast over the supplied physical conditions - type ArrayLike
    t0_k: ArrayLike,  # t0_k = reference (K) - temperature at which the input property was measured, broadcast over the supplied physical conditions - type ArrayLike
    tcr_per_k: ArrayLike,  # tcr_per_k = coefficient (1/K) - fractional resistance rise per kelvin at the reference temperature, broadcast over the supplied physical conditions - type ArrayLike
) -> (
    float | np.ndarray  # return = ratio (1) - heater resistance divided by its value at the reference temperature, broadcast over the supplied physical conditions - type float | np.ndarray
):
    # Multiplying the temperature offset by the fractional resistance slope gives the change relative to the reference resistance.
    return packing_material_value(1.0 + helper_material_array(tcr_per_k) * (helper_material_array(t_k) - helper_material_array(t0_k)))
