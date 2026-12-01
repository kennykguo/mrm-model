# Convert between heater power, heater-resistor temperature, normalized drive and DAC codes for one ring.
from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray
from mrm.plant import electrical

from mrm.validation.measurements.ring_setup import RingMeasurementSetup


# heater
# the heater resistor, its driver law and the realized DAC of the selected ring.
# StaticRing inherits these conversions for its lock and heat-balance calculations.
class HeaterDriveSetup(RingMeasurementSetup):

    # Heater resistance (ohm) at heater-resistor temperature t_h (K) - R0 (1 + alpha (T_H - T_R0)).
    def _physics_r_heater(
        self: HeaterDriveSetup,  # self = ring (mixed units) - selected heater's cold resistance and temperature coefficient - type HeaterDriveSetup
        t_h: ArrayLike,  # t_h = T_H (K) - heater-resistor temperature - type array-like, broadcast to the input shape
    ) -> np.float64 | NDArray[np.float64]:  # return = R (ohm) - heater resistance with the broadcast input shape - type float64 scalar or ndarray
        # R(T_H) = R0 (1 + alpha (T_H - T_R0)).
        return self.r_cold_ohm * (1.0 + self.tcr_per_k * (np.asarray(t_h, dtype=float) - self.tcr_ref_k))

    # Normalized drive u that delivers heater power p_w (W) at heater-resistor temperature t_h (K).
    # this is the inverse driver law, continued as an odd function for p < 0 so that roots stay bracketed.
    # bench_voltage - u is the voltage in V.
    def physics_u_from_power(
        self: HeaterDriveSetup,  # self = ring (mixed units) - selected heater driver law, full scales and resistor - type HeaterDriveSetup
        p_w: ArrayLike,  # p_w = P_h (W) - heater power - type array-like, broadcast to the input shape
        t_h: ArrayLike,  # t_h = T_H (K) - heater-resistor temperature - type array-like, broadcast to the input shape
    ) -> np.ndarray:  # return = u (drive units) - normalized drive, or V for bench_voltage, with the broadcast input shape - type float64 ndarray
        # p is the heater power in W.
        p = np.asarray(p_w, dtype=float)
        # r is the heater resistance in ohm at T_H.
        r = self._physics_r_heater(t_h)
        sign_p = np.sign(p)
        # continue the inverse law as an odd function of p so that roots stay bracketed.
        abs_p = np.abs(p)
        # voltage drive, or a bench voltage source, inverts P_h = (u V_FS)^2 / R.
        if self.law in (electrical.LAW_VOLTAGE, -1):
            # bench_voltage reports u in V, so its full scale is 1.
            full_scale = 1.0 if self.law == -1 else self.v_fs
            # for voltage drive u = sqrt(P_h R) / V_FS, signed like P_h.
            return sign_p * np.sqrt(abs_p * r) / full_scale
        # current drive inverts P_h = (u I_FS)^2 R.
        if self.law == electrical.LAW_CURRENT:
            # for current drive u = sqrt(P_h / R) / I_FS, signed like P_h.
            return sign_p * np.sqrt(abs_p / r) / self.i_fs
        # power drive is linear in the heater power.
        if self.law == electrical.LAW_POWER:
            # for power drive u = P_h / P_FS.
            return p / self.p_fs
        raise ValueError(f"unknown heater drive law {self.law}")

    # Heater power (W) at drive u, with the TCR solved implicitly (electrical.solver_static_heater_balance).
    # t_pre_k - the heater-resistor temperature without this heater's own power (K).
    # g_self - the heater's own thermal gain (K/W - default Z_hh).
    # the driver's output compliance is applied as in the plant (electrical.solver_heater_power_row).
    # axes - D = drive points.
    def physics_power_from_u(
        self: HeaterDriveSetup,  # self = ring (mixed units) - selected heater driver, resistor and DC thermal gains - type HeaterDriveSetup
        u: ArrayLike,  # u = u (drive units) - normalized drive, or V for bench_voltage - type array-like, shape (D,)
        t_pre_k: ArrayLike,  # t_pre_k = T_pre (K) - heater-resistor temperature without this heater's own power - type array-like, broadcast to (D,)
        g_self: float | None = None,  # g_self = Z_self (K/W) - heater's own thermal gain, or None for Z_hh - type float | None
    ) -> np.ndarray:  # return = P_h (W) - heater power at each drive with the TCR solved - type float64 ndarray, shape (D,)
        u = np.atleast_1d(np.asarray(u, dtype=float))
        # a bench voltage source is a voltage law with u in V.
        if self.law == -1:
            law, v_full_scale = electrical.LAW_VOLTAGE, 1.0
        else:
            # otherwise use the realized driver law and its voltage full scale.
            law, v_full_scale = self.law, self.v_fs
        # solve the TCR implicitly with the heater's own gain, Z_hh by default, from the pre-heater temperature relative to the TCR reference.
        res = electrical.solver_static_heater_balance(drive_frac=u, law=law, v_full_scale_v=v_full_scale,
                                             i_full_scale_a=self.i_fs, p_full_scale_w=self.p_fs,
                                             compliance_v=self.v_comp, r_cold_ohm=self.r_cold_ohm,
                                             tcr_per_k=self.tcr_per_k,
                                             r_th_heater_k_per_w=self.z["hh"] if g_self is None else g_self,
                                             t_base_minus_ref_k=np.asarray(t_pre_k, dtype=float) - self.tcr_ref_k)
        return res["p_w"]

    # True where heater power p_w (W) at heater-resistor temperature t_h (K) needs no more than the driver's compliance voltage - V = sqrt(P R(T_H)) <= V_comp (the inverse law physics_u_from_power ignores compliance).
    def validation_compliance_ok(
        self: HeaterDriveSetup,  # self = ring (mixed units) - selected heater resistor and driver compliance voltage - type HeaterDriveSetup
        p_w: ArrayLike,  # p_w = P_h (W) - heater power - type array-like, broadcast to the input shape
        t_h: ArrayLike,  # t_h = T_H (K) - heater-resistor temperature - type array-like, broadcast to the input shape
    ) -> np.ndarray:  # return = ok (1) - power deliverable within the compliance voltage - type bool ndarray, broadcast input shape
        # p is the heater power in W - negative power needs no voltage.
        p = np.maximum(np.asarray(p_w, dtype=float), 0.0)
        # V = sqrt(P R(T_H)) <= V_comp, with a relative tolerance of 1e-12.
        return np.sqrt(p * self._physics_r_heater(t_h)) <= self.v_comp * (1.0 + 1e-12)

    # (codes, u, monotone envelope of u) of every DAC code through the realized DAC transfer (cached).
    # axes - C = DAC codes.
    def _cache_dac_transfer(
        self: HeaterDriveSetup,  # self = ring (mixed units) - selected DAC width, bit errors and INL bow - type HeaterDriveSetup
    ) -> tuple[
        NDArray[np.float64],  # return[0] = codes (codes) - every DAC code - type float64 ndarray, shape (C,)
        NDArray[np.float64],  # return[1] = u (drive units) - normalized drive of each code - type float64 ndarray, shape (C,)
        NDArray[np.float64],  # return[2] = u_monotone (drive units) - running maximum of the drive over the codes - type float64 ndarray, shape (C,)
    ]:
        # build the table on first use.
        if self._dac_table is None:
            # a bench voltage source bypasses the DAC.
            if self.law == -1:
                raise ValueError("bench_voltage has no DAC codes")
            # every code of the bits-wide DAC.
            codes = np.arange(1 << self.bits, dtype=np.int64)
            u = np.empty(codes.size)
            # the realized DAC transfer with its bit errors and INL bow.
            electrical.physics_heater_drive_target_row(codes, self.bits, self.bit_err_lsb,
                                         self.inl_bow_lsb, u)
            # the monotone envelope keeps the inverse transfer single-valued where DNL bends it.
            self._dac_table = (codes.astype(float), u, np.maximum.accumulate(u))
        return self._dac_table

    # Normalized drive of DAC codes through the realized DAC transfer (bit errors and INL bow included).
    def physics_code_to_u(
        self: HeaterDriveSetup,  # self = ring (mixed units) - selected DAC transfer - type HeaterDriveSetup
        code: ArrayLike,  # code = code (codes) - DAC codes, possibly fractional - type array-like, broadcast to the input shape
    ) -> np.ndarray:  # return = u (drive units) - normalized drive with the broadcast input shape - type float64 ndarray
        # u is the tabulated normalized drive of each DAC code.
        codes, u, _ = self._cache_dac_transfer()
        # interpolate the realized transfer linearly between codes.
        return np.interp(np.asarray(code, dtype=float), codes, u)

    # Inverse DAC transfer (fractional code, linear between codes - monotone envelope where DNL bends it).
    def physics_u_to_code(
        self: HeaterDriveSetup,  # self = ring (mixed units) - selected DAC transfer - type HeaterDriveSetup
        u: ArrayLike,  # u = u (drive units) - normalized drive - type array-like, broadcast to the input shape
    ) -> np.ndarray:  # return = code (codes) - fractional DAC code with the broadcast input shape - type float64 ndarray
        codes, _, u_monotone = self._cache_dac_transfer()
        # invert through the monotone envelope, linear between codes.
        return np.interp(np.asarray(u, dtype=float), u_monotone, codes)
