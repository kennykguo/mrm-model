# physical constants and scalar conversion helpers.
# internal calculations use SI.
# configuration conversion belongs to params.units.helper_to_si.
# helpers here serve scripts and checks.
# SI defining constants are exact.
# EPS0 is a measured vacuum permittivity.
import math

import numpy as np

RealValue = float | np.ndarray

C0 = 299_792_458.0            # speed of light in vacuum, m/s
Q_E = 1.602_176_634e-19       # elementary charge, C
H_PLANCK = 6.626_070_15e-34   # Planck constant, J s
K_B = 1.380_649e-23           # Boltzmann constant, J/K
EPS0 = 8.854_187_8128e-12     # vacuum permittivity, F/m
T0_K = 273.15                 # 0 degC in K


# convert an absolute Celsius temperature to kelvin.
def physics_kelvin_from_celsius(
    t_c: RealValue,  # t_c = T_C (°C) - absolute temperature - type real scalar or NumPy array, broadcast shape
) -> (
    RealValue  # return = T (K) - absolute temperature - type real scalar or NumPy array, broadcast shape
):
    # Celsius and kelvin have equal degree sizes and zero points separated by 273.15 K.
    return t_c + T0_K


# express an absolute temperature on the Celsius scale.
def physics_celsius_from_kelvin(
    t_k: RealValue,  # t_k = T (K) - absolute temperature - type real scalar or NumPy array, broadcast shape
) -> (
    RealValue  # return = T_C (°C) - absolute Celsius temperature - type real scalar or NumPy array, broadcast shape
):
    # subtract the kelvin temperature of zero degrees Celsius to shift the origin.
    return t_k - T0_K


# recover the power ratio represented by a decibel difference.
def physics_power_ratio_from_decibels(
    db: RealValue,  # db = D (dB) - logarithmic power ratio - type real scalar or NumPy array, broadcast shape
) -> (
    RealValue  # return = r (1) - linear power ratio - type real scalar or NumPy array, broadcast shape
):
    # a tenfold increase in power adds ten decibels.
    return 10.0 ** (db / 10.0)


# express a linear power ratio in decibels.
def physics_decibels_from_power_ratio(
    x: float,  # x = r (1) - linear power ratio - type float scalar
) -> (
    float  # return = D (dB) - logarithmic power ratio - type float scalar
):
    # clip ratios below 1e-300 before taking the logarithm so the reported floor is −3000 dB.
    return 10.0 * math.log10(max(x, 1e-300))


# recover the power in watts from a reading in dBm.
def physics_watts_from_dbm(
    dbm: RealValue,  # dbm = L (dBm) - power level relative to one milliwatt - type real scalar or NumPy array, broadcast shape
) -> (
    RealValue  # return = P (W) - absolute power - type real scalar or NumPy array, broadcast shape
):
    # the base-ten exponential gives a power ratio relative to 0.001 W.
    return 1e-3 * 10.0 ** (dbm / 10.0)


# express power in decibels relative to one milliwatt.
def physics_dbm_from_watts(
    w: float,  # w = P (W) - absolute power - type float scalar
) -> (
    float  # return = L (dBm) - power level relative to one milliwatt - type float scalar
):
    # floor the input at 1e-300 W so the logarithm of the milliwatt-relative ratio stays finite.
    return 10.0 * math.log10(max(w, 1e-300) / 1e-3)


# calculate optical frequency in cycles per second.
def physics_frequency_from_vacuum_wavelength(
    lam_m: RealValue,  # lam_m = lambda (m) - vacuum wavelength - type real scalar or NumPy array, broadcast shape
) -> (
    RealValue  # return = f (Hz) - optical frequency - type real scalar or NumPy array, broadcast shape
):
    # one optical cycle travels one vacuum wavelength at speed C0 (m/s).
    return C0 / lam_m


# calculate the vacuum wavelength of an optical carrier.
def physics_vacuum_wavelength_from_frequency(
    f_hz: RealValue,  # f_hz = f (Hz) - optical frequency in cycles per second - type real scalar or NumPy array, broadcast shape
) -> (
    RealValue  # return = lambda (m) - vacuum wavelength - type real scalar or NumPy array, broadcast shape
):
    # light travels at C0 (m/s) for one period of 1/f seconds.
    return C0 / f_hz


# convert a narrow frequency interval to its local wavelength scale.
def physics_wavelength_interval_from_frequency(
    df_hz: RealValue,  # df_hz = df (Hz) - frequency interval whose sign is retained - type real scalar or NumPy array, broadcast shape
    lam_m: RealValue,  # lam_m = lambda (m) - vacuum wavelength of the carrier - type real scalar or NumPy array, broadcast shape
) -> (
    RealValue  # return = dlambda (m) - wavelength interval on the same sign convention - type real scalar or NumPy array, broadcast shape
):
    # the magnitude of the slope of lambda = C0/f is lambda²/C0. Using its magnitude preserves the input sign.
    return df_hz * lam_m * lam_m / C0


# convert a narrow wavelength interval to its local frequency scale.
def physics_frequency_interval_from_wavelength(
    dlam_m: RealValue,  # dlam_m = dlambda (m) - wavelength interval whose sign is retained - type real scalar or NumPy array, broadcast shape
    lam_m: RealValue,  # lam_m = lambda (m) - vacuum wavelength of the carrier - type real scalar or NumPy array, broadcast shape
) -> (
    RealValue  # return = df (Hz) - frequency interval on the same sign convention - type real scalar or NumPy array, broadcast shape
):
    # the magnitude of the slope of f = C0/lambda is C0/lambda². Using its magnitude preserves the input sign.
    return dlam_m * C0 / (lam_m * lam_m)
