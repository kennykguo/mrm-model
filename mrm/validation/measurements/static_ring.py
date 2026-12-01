# Evaluate one ring at the biases, temperatures and optical powers of a measurement.
from __future__ import annotations

import dataclasses
import functools
import math
import numpy as np
from scipy import optimize
from collections.abc import Iterable
from numpy.typing import ArrayLike, NDArray
from mrm.plant import electrical
from mrm.plant import optics
from mrm.plant import phase
from mrm.units import C0

from mrm.validation.measurements.heater_drive import HeaterDriveSetup
from mrm.validation.measurements.buffers import _helper_refine_argmax, _helper_writeable_full


# the static ring
# steady state of one locked ring in one world.
# mode names the rule in StaticRing.physics_lock.
# order is the resonance order relative to the design order.
# t_ring_k is the lock temperature in K.
# t_res_k is the ring temperature for exact resonance on the line.
# p_abs_w is absorbed heat in W.
# with lines='all', it includes absorption from the other lines.
# p_drop_w is total power at the drop monitor in W.
# p_drop_other_w is its share from the other lines.
# p_thru_w is the own-line through power in W.
# reloma is |T1 - T0|, or OMA / P_in, at the through port.
# drop_peak_w is the peak drop power on the lock grid in W.
# p_j_w and p_d_w are junction and driver heat from data in W.
# p_heater_w is heater power in W.
# t_heater_k is the heater-resistor temperature in K.
# u is normalized drive, or V for bench_voltage.
# stable is true where required drive increases with ring temperature.
# this tests fixed-drive stability.
# detuning_m is the line wavelength minus the resonance wavelength in m.
# t_pd_k is the PD observer temperature in K from this ring's own heat sources.
# it sets the dark current.
# p_bus_w is background input power at the ring in W.
# it includes all lines with lines='all'.
@dataclasses.dataclass
class LockPoint:
    mode: str
    order: int
    t_ring_k: float
    t_res_k: float
    p_abs_w: float
    p_drop_w: float
    p_thru_w: float
    reloma: float
    drop_peak_w: float
    p_j_w: float
    p_d_w: float
    p_heater_w: float
    t_heater_k: float
    u: float
    stable: bool
    detuning_m: float
    t_pd_k: float = math.nan
    p_drop_other_w: float = 0.0
    p_bus_w: float = math.nan


# solve the steady state of ring n in world b of a realized PlantParams pp.
# topology selects add_drop or all_pass.
# all_pass removes the drop coupler by setting K^2_drop = 0.
# CAL-1 compares both topologies for loaded Q.
# CAL-2 and VAL-2a/b compare notch depth for the topologies listed by their targets.
# driver_law overrides the heater law.
# bench_voltage means u is voltage in V.
# z stores DC thermal gains in K/W for this ring's own heat sources.
# each key is source then observer.
# sources are h for heater, o for waveguide absorption, j for junction and d for driver.
# observers are r for mode-weighted ring temperature, h for heater resistor and p for monitor PD.
# for example, z['hr'] gives ring rise per W of heater power.
# the other rings are dark with heaters off unless the caller adds their heat.
# see physics_heat_balance for the temperature-based solve.
# HeaterDriveSetup supplies the heater resistance, driver-law and DAC-code conversions.
class StaticRing(HeaterDriveSetup):

    # optics
    # evaluate ring optics at wavelengths lam (L,) in m and ring temperatures t_ring (M,) in K.
    # t_heater gives heater-resistor temperatures (M,) in K for the loss model.
    # None uses t_ring.
    # v_lo and v_hi are scalar or (M,) reverse biases in V for NRZ levels 0 and 1.
    # v_hi=None means CW at v_lo.
    # the result holds through, drop, intrinsic-loss and absorbed-heat fractions for both levels, each (M, L).
    # absorbed heat is eta times intrinsic loss.
    # shift is (M, 2) in m, cj is (M, 2) in F and rs is (M, 2) in ohm.
    # k2t and k2d are power couplings, a0 is level-0 round-trip amplitude and trt is round-trip time in s.
    # each is (M, L).
    # flags has shape (M,).
    # axes - L = wavelengths, M = ring temperatures.
    def physics_optics(
        self: StaticRing,  # self = ring (mixed units) - selected ring's packed optical parameters and junction tables - type StaticRing
        lam: ArrayLike,  # lam = lambda (m) - laser wavelengths - type array-like, shape (L,)
        t_ring: ArrayLike,  # t_ring = T_ring (K) - ring temperatures - type array-like, shape (M,)
        t_heater: ArrayLike | None = None,  # t_heater = T_H (K) - heater-resistor temperatures for the loss model, or None for t_ring - type array-like, broadcast to (M,), or None
        v_lo: ArrayLike = 0.0,  # v_lo = V_0 (V) - level-0 reverse bias - type array-like, broadcast to (M,)
        v_hi: ArrayLike | None = None,  # v_hi = V_1 (V) - level-1 reverse bias, or None for CW at v_lo - type array-like, broadcast to (M,), or None
    ) -> dict:  # return = optics (mixed units) - thru, drop, loss and abs fractions per level shape (M, L), shift, cj and rs shape (M, 2), k2t, k2d, a0 and trt shape (M, L), flags shape (M,) - type dict
        lam = np.ascontiguousarray(np.atleast_1d(np.asarray(lam, dtype=float)))
        t_ring_k = np.ascontiguousarray(np.atleast_1d(np.asarray(t_ring, dtype=float)))
        M, L = t_ring_k.size, lam.size
        # use writable contiguous arrays because the compiled row functions require them
        t_heater_k = t_ring_k if t_heater is None else _helper_writeable_full(t_heater, (M,))
        v0 = _helper_writeable_full(v_lo, (M,))
        cw = v_hi is None
        # v_hi=None means CW at v_lo, so level 1 repeats the level-0 bias.
        v1 = v0 if cw else _helper_writeable_full(v_hi, (M,))
        rp = _helper_writeable_full(self.rp, (M, phase.RING_PARAMETER_COLUMN_COUNT))
        # phase.physics_evaluate_ring_optical_inputs returns phase, amplitude and heat fraction eta for each level.
        # it also returns couplings, round-trip time, junction shift, capacitance, series resistance and flags.
        out = {k: np.zeros((M, L)) for k in ("phi0", "phi1", "a0", "a1", "e0", "e1", "k2t", "k2d", "trt")}
        out.update(shift=np.zeros((M, 2)), cj=np.zeros((M, 2)), rs=np.zeros((M, 2)), flags=np.zeros(M, np.int8))
        dn_tab, al_tab, c_tab, rs_tab = self.junction_tables
        phase.physics_evaluate_ring_optical_inputs(rp, lam, t_ring_k, t_heater_k, v0, v1, self.grid, dn_tab, al_tab, c_tab, rs_tab,
                              out["phi0"], out["phi1"], out["a0"], out["a1"], out["e0"], out["e1"], out["k2t"],
                              out["k2d"], out["trt"], out["shift"], out["cj"], out["rs"], out["flags"])
        # exact level-0 ring response from its round-trip phase, couplings, amplitude and round-trip time.
        exact0 = optics.physics_evaluate_exact_ring_response(out["phi0"], out["k2t"], out["k2d"], out["a0"], out["trt"], rb=self.rb)
        # port power fractions are the squared field magnitudes |t|^2 and |d|^2.
        res = {"thru0": np.abs(exact0.thru) ** 2, "drop0": np.abs(exact0.drop) ** 2, "loss0": exact0.p_loss}
        # absorbed heat is eta times intrinsic loss.
        res["abs0"] = out["e0"] * res["loss0"]
        # CW repeats the level-0 response for level 1.
        if cw:
            # copy each level-0 fraction to its level-1 key.
            for k in ("thru", "drop", "loss", "abs"):
                # the level-1 key holds the same fraction as the level-0 key.
                res[k + "1"] = res[k + "0"]
        else:
            # NRZ evaluates the exact response at level 1 as well.
            exact1 = optics.physics_evaluate_exact_ring_response(out["phi1"], out["k2t"], out["k2d"], out["a1"], out["trt"], rb=self.rb)
            # squared field magnitudes give the level-1 port fractions.
            res.update(thru1=np.abs(exact1.thru) ** 2, drop1=np.abs(exact1.drop) ** 2, loss1=exact1.p_loss)
            # absorbed heat is eta times intrinsic loss at level 1.
            res["abs1"] = out["e1"] * res["loss1"]
        res.update(shift=out["shift"], cj=out["cj"], rs=out["rs"], k2t=out["k2t"], k2d=out["k2d"], a0=out["a0"],
                   trt=out["trt"], flags=out["flags"])
        return res

    # resonance shift (m) of the junction alone at reverse bias v (V), relative to the reference bias.
    # axes - M = bias points.
    def physics_junction_shift_m(
        self: StaticRing,  # self = ring (mixed units) - selected ring's packed optical parameters and junction tables - type StaticRing
        v: ArrayLike,  # v = V (V) - reverse bias at each point - type array-like, shape (M,)
    ) -> np.ndarray:  # return = shift (m) - resonance shift of the junction alone relative to the reference bias - type float64 ndarray, shape (M,)
        v = np.ascontiguousarray(np.atleast_1d(np.asarray(v, dtype=float)))
        M = v.size
        rp = _helper_writeable_full(self.rp, (M, phase.RING_PARAMETER_COLUMN_COUNT))
        shift_m, fca_loss, c_j, r_s = (np.zeros(M) for _ in range(4))
        flags = np.zeros(M, np.int8)
        dn_tab, al_tab, c_tab, rs_tab = self.junction_tables
        # hold the ring at its reference temperature so only the junction moves the resonance.
        phase.physics_evaluate_ring_resonance_shifts(rp, np.full(M, self.t_ref), v, self.grid, dn_tab, al_tab, c_tab, rs_tab, shift_m,
                                  fca_loss, c_j, r_s, flags)
        return shift_m

    # Integrate the ring's wavelength sensitivity from its cold reference temperature to each point on the sweep.
    # The thermal law keeps the junction bias fixed. The electrical contribution is evaluated separately.
    def physics_thermal_shift_m(
        self: StaticRing,  # self = ring (mixed units) - selected device's optical reference and thermal tuning coefficients - type StaticRing
        t_k: ArrayLike,  # t_k = T (K) - ring temperature at each requested bench point - type ArrayLike
    ) -> float | NDArray[np.float64]:  # return = shift (m) - resonance displacement from the cold optical reference with the broadcast input shape - type float scalar or float64 ndarray
        # t is the ring temperature in K at each bench point.
        # Use the same floating-point temperature representation as the plant's phase calculation.
        t = np.asarray(t_k, dtype=float)
        # The plant integrates the slope from the cold temperature using the slope and curvature of this ring.
        return phase.physics_thermal_resonance_shift_m(t, self.t_ref, self.s0, self.beta, self.t0)

    # Find the local change in resonance wavelength per kelvin with the junction bias held fixed.
    def physics_s_at(
        self: StaticRing,  # self = ring (mixed units) - measured tuning slope and curvature of the selected ring - type StaticRing
        t_k: ArrayLike,  # t_k = T (K) - ring temperature at each requested bench point - type ArrayLike
    ) -> np.float64 | NDArray[np.float64]:  # return = slope (m/K) - local wavelength sensitivity with the broadcast input shape - type float64 scalar or ndarray
        # The slope at the expansion temperature t0 is s0. Its fractional change per kelvin is beta.
        return self.s0 * (1.0 + self.beta * (np.asarray(t_k, dtype=float) - self.t0))

    # Recover the absolute ring temperature on the positive-slope branch for a required thermal wavelength shift.
    def solver_t_for_shift(
        self: StaticRing,  # self = ring (mixed units) - cold optical reference and temperature law for one ring - type StaticRing
        shift_m: ArrayLike,  # shift_m = displacement (m) - thermal shift from the resonance at the cold reference - type ArrayLike
    ) -> np.float64 | NDArray[np.float64]:  # return = temperature (K) - absolute temperature at each requested shift with the broadcast input shape - type float64 scalar or ndarray
        from mrm.params.device_relations.tuning_curve import solver_ring_rise_from_shift
        # The inverse returns a rise from the cold temperature. The tuning coefficient was measured at t0.
        rise = solver_ring_rise_from_shift(shift_m, s0_m_per_k=self.s0, beta_per_k=self.beta, t_ref_k=self.t0,
                                          t_base_k=self.t_ref)
        # Adding the cold temperature converts the inferred rise into the requested absolute temperature.
        return self.t_ref + rise

    # round-trip phase (rad) of the cold phase curve (T_ref, reference bias) at wavelengths x (L,) in m.
    # axes - L = wavelengths.
    def _physics_phase_at(
        self: StaticRing,  # self = ring (mixed units) - selected ring's packed optical parameters and junction tables - type StaticRing
        x: ArrayLike,  # x = lambda (m) - wavelengths - type array-like, shape (L,)
    ) -> np.ndarray:  # return = phi (rad) - round-trip phase of the cold phase curve - type float64 ndarray, shape (L,)
        x = np.ascontiguousarray(np.atleast_1d(np.asarray(x, dtype=float)))
        rp = np.ascontiguousarray(self.rp[None, :])
        level_outs = [np.zeros((1, x.size)) for _ in range(9)]       # phi0 first (see physics_optics())
        pair_outs = [np.zeros((1, 2)) for _ in range(3)]             # shift, cj, rs
        v_ref = np.array([self.rp[phase.RING_PARAMETER_COLUMN_REFERENCE_REVERSE_BIAS]])
        # the cold phase curve is the optics at T_ref with both levels at the reference bias.
        phase.physics_evaluate_ring_optical_inputs(rp, x, np.array([self.t_ref]), np.array([self.t_ref]), v_ref, v_ref, self.grid,
                              *self.junction_tables, *level_outs, *pair_outs, np.zeros(1, np.int8))
        return level_outs[0][0]

    # Cold position of order m + k minus the cold resonance lambda_res (m), with m the design order.
    # k > 0 are bluer orders.
    # the positions come from the phase model's cold phase curve - the whole comb then translates rigidly with temperature and bias.
    def solver_order_offset_m(
        self: StaticRing,  # self = ring (mixed units) - selected ring with its cold resonance and phase curve - type StaticRing
        k: int = 0,  # k = k (1) - resonance order offset from the design order, positive for bluer orders - type int scalar
    ) -> float:  # return = offset (m) - cold position of order m + k minus the cold resonance - type float scalar
        k = int(k)
        # the design order sits at the cold resonance itself.
        if k == 0:
            return 0.0
        # offsets are kept per order on this ring.
        cache = self.__dict__.setdefault("_orders", {})
        # each order is solved once.
        if k not in cache:
            # the design order m is the cold round-trip phase at lambda_res divided by 2 pi.
            m = round(float(self._physics_phase_at(self.lam_res)[0]) / (2 * math.pi))      # design order
            fsr = _physics_fsr_m(self)
            # order m + k lies about k FSRs blue of the cold resonance.
            guess = self.lam_res - k * fsr
            # find the root within 0.4 FSR of the guess and subtract the cold resonance.
            cache[k] = optimize.brentq(_physics_order_phase_error, guess - 0.4 * fsr, guess + 0.4 * fsr,
                                       args=(self, m, k), xtol=1e-16) - self.lam_res
        return cache[k]

    # Ring temperature (K) at which order m + k (m - the order of the cold resonance) sits exactly at `lam` (m) with the junction at v (V).
    def solver_t_res(
        self: StaticRing,  # self = ring (mixed units) - selected ring with its cold resonance and tuning law - type StaticRing
        lam: float,  # lam = lambda (m) - laser wavelength - type float scalar
        v: float = 0.0,  # v = V (V) - reverse junction bias - type float scalar
        k: int = 0,  # k = k (1) - resonance order offset from the design order - type int scalar
    ) -> float:  # return = T_res (K) - ring temperature at which order m + k sits on lam - type float scalar
        # the thermal shift needed is the line minus the cold resonance, the order offset and the junction shift.
        return float(self.solver_t_for_shift(lam - self.lam_res - self.solver_order_offset_m(k)
                                      - float(self.physics_junction_shift_m(v)[0])))

    # Choose the first resonance order a heater-only ramp can reach from its unpowered temperature.
    def helper_first_order(
        self: StaticRing,  # self = ring (mixed units) - ring whose phase curve determines the resonance crossings - type StaticRing
        lam: float,  # lam = wavelength (m) - laser line at which to seek a crossing - type float scalar
        v: float = 0.0,  # v = bias (V) - reverse junction voltage held during the ramp - type float scalar
        t_floor: float | None = None,  # t_floor = minimum (K) - unpowered ring temperature or None for the cold reference - type float | None
        k_range: Iterable[int] = range(-3, 4),  # k_range = orders (1) - mode offsets from the design resonance to examine - type Iterable[int]
    ) -> int:  # return = order (1) - reachable mode with the lowest crossing temperature - type int scalar
        # With no separate heater-off measurement, start the ramp at the optical reference temperature.
        t_floor_k = self.t_ref if t_floor is None else float(t_floor)
        lowest = math.inf
        order = None
        # Different longitudinal orders can cross the same line at different temperatures.
        for k in k_range:
            # An order can fall outside the invertible part of the thermal tuning curve.
            try:
                crossing = self.solver_t_res(lam, v, k)
            except ValueError:
                # A missing crossing for this order leaves the other orders available.
                continue
            # Heating only increases temperature. The first reachable crossing is closest to the starting point.
            if t_floor_k <= crossing < lowest:
                lowest, order = crossing, k
        # Returning the design order here would report a lock that needs cooling or has no modeled crossing.
        if order is None:
            raise ValueError("no reachable resonance order at or above the heater-off temperature")
        return order

    # the loaded linewidth (FWHM) in ring-temperature units, lambda/Q_L / s(T) (K).
    def physics_linewidth_k(
        self: StaticRing,  # self = ring (mixed units) - selected ring with its cold resonance, loaded Q and tuning law - type StaticRing
        t_k: float | None = None,  # t_k = T (K) - ring temperature at which the slope is taken, or None for the cold reference temperature - type float | None
    ) -> float:  # return = width (K) - loaded linewidth in ring-temperature units - type float scalar
        # t is the ring temperature in K - the cold reference temperature when none is given.
        t = self.t_ref if t_k is None else t_k
        # FWHM in temperature units is (lambda / Q_L) / s(T).
        return float(self.lam_res / self.q_loaded / self.physics_s_at(t))

    # junction and data
    # (v_lo, v_hi) in V - the NRZ levels at DC bias bias_v (electrical.physics_binary_voltage_levels_row - level 1 = v_hi).
    def physics_nrz_levels(
        self: StaticRing,  # self = ring (mixed units) - selected ring's datapath swing and level convention - type StaticRing
        bias_v: float,  # bias_v = V_bias (V) - DC reverse bias - type float scalar
        swing_scale: float = 1.0,  # swing_scale = scale (1) - multiplier on the datapath peak-to-peak swing - type float scalar
    ) -> tuple[
        float,  # return[0] = v_lo (V) - reverse bias of NRZ level 0 - type float scalar
        float,  # return[1] = v_hi (V) - reverse bias of NRZ level 1 - type float scalar
    ]:
        lo, hi, flags = np.zeros(1), np.zeros(1), np.zeros(1, np.int8)
        # the levels of the datapath swing, scaled by swing_scale, around the DC bias.
        electrical.physics_binary_voltage_levels_row(np.array([float(bias_v)]), np.array([self.swing_pp_v * swing_scale]),
                                  self.level_mode, electrical.JUNCTION_GRID_V_MIN, electrical.JUNCTION_GRID_V_MAX,
                                  lo, hi, flags)
        return (
            float(lo[0]),
            float(hi[0]),
        )

    # (P_j, P_d) in W - the junction CV^2 heat and the driver heat of random NRZ data at the levels v_lo, v_hi.
    def physics_data_heat(
        self: StaticRing,  # self = ring (mixed units) - selected junction tables, data rate and driver heat coefficients - type StaticRing
        v_lo: float,  # v_lo = V_0 (V) - reverse bias of NRZ level 0 - type float scalar
        v_hi: float,  # v_hi = V_1 (V) - reverse bias of NRZ level 1 - type float scalar
        *,
        enable: bool = True,  # enable = data (1) - whether random NRZ data drives the junction - type bool scalar
    ) -> tuple[
        float,  # return[0] = P_j (W) - junction C V^2 heat - type float scalar
        float,  # return[1] = P_d (W) - driver heat - type float scalar
    ]:
        # without data there is no junction or driver heat.
        if not enable:
            return (
                0.0,
                0.0,
            )
        grid = self.grid
        c_tab = self.junction_tables[2]                  # capacitance column
        c_eff_f = np.zeros(1)
        # effective junction capacitance over the swing from v_lo to v_hi.
        electrical.physics_effective_swing_capacitance_row(np.array([v_lo]), np.array([v_hi]), grid, c_tab,
                                                  np.array([self.rp[phase.RING_PARAMETER_COLUMN_JUNCTION_FILL_FRACTION]]),
                                                  np.array([self.rp[phase.RING_PARAMETER_COLUMN_ROUND_TRIP_LENGTH]]), c_eff_f)
        # o is the optics at the line and reference temperature, which gives the series resistance of each level.
        o = self.physics_optics(self.lam_line, [self.t_ref], None, v_lo, v_hi)
        r_s = 0.5 * float(o["rs"][0, 0] + o["rs"][0, 1])     # series resistance, mean of the two levels (ohm)
        p_j, p_d = np.zeros(1), np.zeros(1)
        r_drv, p_static, e_transition = self._driver_heat_params
        # junction and driver heat at the swing v_hi - v_lo - a non-finite bit rate or driver resistance counts as zero.
        electrical.physics_switching_heat_row(c_eff_f, np.array([v_hi - v_lo]),
                                          self.bitrate_hz if math.isfinite(self.bitrate_hz) else 0.0,
                                          np.array([self.transition_density]), np.array([1.0]),
                                          np.array([r_s]), np.array([r_drv if math.isfinite(r_drv) else 0.0]),
                                          np.array([p_static]), np.array([e_transition]), 0, p_j, p_d)
        return (
            float(p_j[0]),
            float(p_d[0]),
        )

    # monitor
    # Monitor photocurrent (signal + dark) in A for drop power p_drop_w (W) at the PD (sensing.MonitorHw).
    # p_bus_w - the line power at the ring (W), the monitor's background input.
    # t_pd_k - PD temperature (K) for the dark current (None - the dark-current reference temperature T0, so the dark current is I0).
    # axes - P = drop power points.
    def physics_monitor_current_a(
        self: StaticRing,  # self = ring (mixed units) - selected world and ring with the bank's monitor hardware - type StaticRing
        p_drop_w: ArrayLike,  # p_drop_w = P_drop (W) - drop power at the PD - type array-like, shape (P,)
        p_bus_w: ArrayLike = 0.0,  # p_bus_w = P_bus (W) - line power at the ring, the monitor's background input - type array-like, scalar or shape (P,)
        t_pd_k: ArrayLike | None = None,  # t_pd_k = T_PD (K) - PD temperature for the dark current, or None for the dark-current reference temperature - type array-like, scalar or shape (P,), or None
    ) -> np.ndarray:  # return = I_mon (A) - monitor photocurrent, signal plus dark - type float64 ndarray, shape (P,)
        hw = self._monitor_hw
        # p is the drop power in W at each point.
        p = np.atleast_1d(np.asarray(p_drop_w, dtype=float))
        out = np.empty(p.shape)
        # evaluate the bank monitor with only this ring lit, one point at a time.
        for i, p_drop in enumerate(p.ravel()):
            p_drop_bn = np.zeros((hw.B, hw.N))
            p_drop_bn[self.b, self.n] = p_drop
            p_bus_bn = np.zeros((hw.B, hw.N))
            # a scalar bus power applies to every point.
            p_bus_bn[self.b, self.n] = float(np.asarray(p_bus_w).ravel()[i if np.size(p_bus_w) > 1 else 0])
            # t is the PD temperature in K of every world and ring, or None for the dark-current reference temperature.
            t = None
            # a given PD temperature sets the dark current - a scalar applies to every point.
            if t_pd_k is not None:
                # a scalar PD temperature is reused at every point - otherwise take point i.
                t = np.full((hw.B, hw.N), float(np.asarray(t_pd_k).ravel()[i if np.size(t_pd_k) > 1 else 0]))
            i_signal, i_dark = hw.physics_signal_and_dark_currents(p_drop_bn, p_bus_bn, t)
            # the monitor photocurrent is signal plus dark current.
            out.ravel()[i] = i_signal[self.b, self.n] + i_dark[self.b, self.n]
        return out

    # static states
    # (absorbed heat, drop power) in W, each (M,), from every TX line except the ring's own.
    # Evaluated on the ring-temperature grid t_grid (M,) in K, as the level average for NRZ.
    # `p_lines_w` (L,) - the line powers at this ring (W - default - the chip-input powers, that is no upstream filtering - `_solver_bank_codes` passes the bus-filtered ones).
    # every order of the ring counts (the exact ring is periodic), so a neighbouring order near another line (BND-1, the adjacent-order bound) shows up here.
    # axes - M = ring temperatures, L = laser lines.
    def physics_other_lines_terms(
        self: StaticRing,  # self = ring (mixed units) - selected ring with its line wavelengths, other-line indices and chip-input powers - type StaticRing
        t_grid: ArrayLike,  # t_grid = T_ring (K) - ring-temperature grid - type array-like, shape (M,)
        t_heater: ArrayLike | None = None,  # t_heater = T_H (K) - heater-resistor temperatures for the loss model, or None for t_grid - type array-like, broadcast to (M,), or None
        v_lo: float = 0.0,  # v_lo = V_0 (V) - level-0 reverse bias - type float scalar
        v_hi: float | None = None,  # v_hi = V_1 (V) - level-1 reverse bias, or None for CW at v_lo - type float | None
        rho: float = 0.5,  # rho = rho (1) - probability of NRZ level 1 - type float scalar
        p_lines_w: ArrayLike | None = None,  # p_lines_w = P_lines (W) - line powers at this ring, or None for the chip-input powers - type array-like, shape (L,), or None
    ) -> tuple[
        np.ndarray,  # return[0] = P_abs (W) - absorbed heat from the other lines - type float64 ndarray, shape (M,)
        np.ndarray,  # return[1] = P_drop (W) - drop power from the other lines - type float64 ndarray, shape (M,)
    ]:
        tg = np.atleast_1d(np.asarray(t_grid, dtype=float))
        # a ring with no other TX lines receives no heat or drop power from them.
        if self.other_lines.size == 0:
            return (
                np.zeros(tg.size),
                np.zeros(tg.size),
            )
        other = self.other_lines
        # o is this ring's optics at every other line's wavelength on the temperature grid.
        o = self.physics_optics(self.lam_lines[other], tg, t_heater, v_lo, v_hi)
        # CW has no level 1, so its probability is zero.
        rho_ = 0.0 if v_hi is None else float(rho)
        # p is the power in W of each other line - the chip-input powers unless p_lines_w is given.
        p = (self.p_lines_w if p_lines_w is None else np.asarray(p_lines_w, dtype=float))[other]
        # level-averaged absorbed fraction rho A_1 + (1 - rho) A_0, summed over the lines weighted by their powers.
        p_abs_w = (rho_ * o["abs1"] + (1.0 - rho_) * o["abs0"]) @ p
        # level-averaged drop fraction, summed over the lines weighted by their powers.
        p_drop_w = (rho_ * o["drop1"] + (1.0 - rho_) * o["drop0"]) @ p
        return (
            p_abs_w,
            p_drop_w,
        )

    # solve optics and heat balance on ring temperatures t_grid (M,) in K and wavelengths lam (L,) in m.
    # v_lo and v_hi are junction reverse biases in V.
    # p_j and p_d are data heat in W.
    # agg_r and agg_h are aggressor rises at the ring and heater resistor in K.
    # optical fractions and thermal outputs have shape (M, L).
    # see optics for auxiliary output shapes.
    # lines='own' uses only the probe line.
    # lines='all' adds absorbed heat and drop leakage from the other TX
    # lines.
    # p_lines_w gives their powers in W, or None uses chip-input powers.
    # drop_other_w has shape (M,).
    # heater temperature changes optical loss only when dln_alpha_dt_heater is nonzero.
    # in that case, update the optics at the estimated heater temperature for heater_loss_passes passes, with at least one pass.
    # axes - M = ring temperatures, L = wavelengths.
    def physics_state_grid(
        self: StaticRing,  # self = ring (mixed units) - selected ring's optics, DC thermal gains and heater driver - type StaticRing
        lam: ArrayLike,  # lam = lambda (m) - probe wavelengths - type array-like, shape (L,)
        t_grid: ArrayLike,  # t_grid = T_ring (K) - ring-temperature grid - type array-like, shape (M,)
        *,
        t_base: float,  # t_base = t_base (K) - stage temperature - type float scalar
        p_in_w: float,  # p_in_w = p_in_w (W) - probe-line power at the ring - type float scalar
        v_lo: float = 0.0,  # v_lo = V_0 (V) - level-0 junction reverse bias - type float scalar
        v_hi: float | None = None,  # v_hi = V_1 (V) - level-1 junction reverse bias, or None for CW at v_lo - type float | None
        rho: float = 0.5,  # rho = rho (1) - the probability of NRZ level 1 - type float scalar
        p_j: float = 0.0,  # p_j = P_j (W) - junction heat from data - type float scalar
        p_d: float = 0.0,  # p_d = P_d (W) - driver heat from data - type float scalar
        agg_r: float = 0.0,  # agg_r = agg_r (K) - aggressor rise at the ring - type float scalar
        agg_h: float = 0.0,  # agg_h = agg_h (K) - aggressor rise at the heater resistor - type float scalar
        heater_loss_passes: int = 2,  # heater_loss_passes = passes (1) - optics updates at the estimated heater temperature, at least one - type int scalar
        lines: str = "own",  # lines = lines (1) - own uses only the probe line, all adds heat and drop leakage from the other TX lines - type str scalar
        p_lines_w: ArrayLike | None = None,  # p_lines_w = P_lines (W) - powers of every line at the ring, or None for chip-input powers - type array-like, shape (number of lines,), or None
    ) -> dict:  # return = state (mixed units) - optics and heat balance of physics_heat_balance, fractions and thermal outputs shape (M, L), drop_other_w shape (M,) - type dict
        # only the probe line or all TX lines are defined.
        if lines not in ("own", "all"):
            raise ValueError(f"lines must be 'own' or 'all', got {lines!r}")
        tg = np.asarray(t_grid, dtype=float)
        lam = np.atleast_1d(np.asarray(lam, dtype=float))
        kw = dict(t_base=t_base, p_in_w=p_in_w, v_lo=v_lo, v_hi=v_hi, rho=rho, p_j=p_j, p_d=p_d, agg_r=agg_r,
                  agg_h=agg_h)
        # heater temperature changes optical loss only when dln_alpha_dt_heater is nonzero - here it is zero, so one balance suffices.
        if self.rp[phase.RING_PARAMETER_COLUMN_LOG_LOSS_HEATER_TEMPERATURE_DERIVATIVE] == 0.0:
            # lines='all' adds absorbed heat and drop leakage from the other TX lines - lines='own' adds none.
            extra = self.physics_other_lines_terms(tg, None, v_lo, v_hi, rho, p_lines_w) if lines == "all" else (0.0, 0.0)
            # optics at t_grid alone are exact here, so a single heat balance is the result.
            return self.physics_heat_balance(self.physics_optics(lam, tg, None, v_lo, v_hi), tg, p_abs_extra=extra[0],
                                     p_drop_extra=extra[1], **kw)
        if lam.size > 1:                     # the heater temperature differs per wavelength - one column at a time
            cols = [self.physics_state_grid(lam[i:i + 1], tg, heater_loss_passes=heater_loss_passes, lines=lines,
                                    p_lines_w=p_lines_w, **kw) for i in range(lam.size)]
            out = {}
            # join the single-wavelength columns back into (M, L) outputs.
            for k, v in cols[0].items():
                # (M, 1) arrays are joined along the wavelength axis - other entries are taken from the first column.
                out[k] = (np.concatenate([c[k] for c in cols], axis=1) if isinstance(v, np.ndarray) and v.ndim == 2
                          and v.shape[1] == 1 else v)
            # every wavelength column has now had its own heater-loss passes.
            return out
        # z is this ring's DC thermal gains in K/W, keyed by source then observer.
        z = self.z
        t_h = tg + (z["hh"] / z["hr"] - 1.0) * (tg - t_base)          # first guess - heater-only ratio
        # update the optics at the estimated heater temperature, with at least one pass.
        for _ in range(max(1, int(heater_loss_passes))):
            # lines='all' adds absorbed heat and drop leakage from the other TX lines - lines='own' adds none.
            extra = self.physics_other_lines_terms(tg, t_h, v_lo, v_hi, rho, p_lines_w) if lines == "all" else (0.0, 0.0)
            # o is the heat balance with optics at the current heater-resistor estimate.
            o = self.physics_heat_balance(self.physics_optics(lam, tg, t_h, v_lo, v_hi), tg, p_abs_extra=extra[0],
                                  p_drop_extra=extra[1], **kw)
            t_h = o["t_h"][:, 0]
        return o

    # find the heater power and drive that sustain each ring temperature in t_grid (M,) in K.
    # o contains optics from physics_optics or physics_state_grid.
    # return a new dict without changing o.
    # p_abs, p_h, t_h, u and t_pd have shape (M, L).
    # power is in W and temperature is in K.
    # drop_avg and thru_avg are level-averaged fractions of probe power.
    # reloma is |T1 - T0|.
    # p_abs_extra and p_drop_extra are scalar or (M,) powers in W from the other lines.
    # drop_other_w stores their drop power with shape (M,).
    # use temperature as the independent variable so the required heater power is explicit.
    # for each temperature T and wavelength, with rho the probability of level 1, P_abs(T) = P_in [rho A_1(T) + (1 - rho) A_0(T)] + P_abs_extra
    # P_h(T) = (T - T_base - Z_or P_abs - Z_jr P_j - Z_dr P_d - agg_r) / Z_hr
    # T_H(T) = T_base + Z_hh P_h + Z_oh P_abs + Z_jh P_j + Z_dh P_d + agg_h
    # A_0 and A_1 are absorbed-heat fractions.
    # P_j and P_d are junction and driver heat in W.
    # agg_r and agg_h are aggressor temperature rises in K.
    # StaticRing defines the Z source-observer keys.
    # physics_u_from_power inverts the driver law at R(T_H) = R0 (1 + alpha (T_H - T_R0)).
    # R0 is cold resistance in ohm, alpha is TCR in 1/K and T_R0 is its reference temperature in K.
    # for voltage drive u = sqrt(P_h R) / V_FS.
    # for current drive u = sqrt(P_h / R) / I_FS.
    # for power drive u = P_h / P_FS.
    # axes - M = ring temperatures, L = wavelengths.
    def physics_heat_balance(
        self: StaticRing,  # self = ring (mixed units) - selected ring's DC thermal gains Z and heater driver - type StaticRing
        o: dict,  # o = optics (mixed units) - optics from physics_optics or physics_state_grid, fractions shape (M, L) - type dict
        t_grid: ArrayLike,  # t_grid = T (K) - ring-temperature grid - type array-like, shape (M,)
        *,
        t_base: float,  # t_base = T_base (K) - stage temperature - type float scalar
        p_in_w: float,  # p_in_w = P_in (W) - probe-line power at the ring - type float scalar
        v_lo: float = 0.0,  # v_lo = V_0 (V) - level-0 junction reverse bias - type float scalar
        v_hi: float | None = None,  # v_hi = V_1 (V) - level-1 junction reverse bias, or None for CW, which sets rho to zero - type float | None
        rho: float = 0.5,  # rho = rho (1) - probability of NRZ level 1 - type float scalar
        p_j: float = 0.0,  # p_j = P_j (W) - junction heat - type float scalar
        p_d: float = 0.0,  # p_d = P_d (W) - driver heat - type float scalar
        agg_r: float = 0.0,  # agg_r = agg_r (K) - aggressor temperature rise at the ring - type float scalar
        agg_h: float = 0.0,  # agg_h = agg_h (K) - aggressor temperature rise at the heater resistor - type float scalar
        p_abs_extra: ArrayLike = 0.0,  # p_abs_extra = P_abs_extra (W) - absorbed heat from the other lines - type array-like, scalar or shape (M,)
        p_drop_extra: ArrayLike = 0.0,  # p_drop_extra = P_drop_extra (W) - drop power from the other lines - type array-like, scalar or shape (M,)
    ) -> dict:  # return = state (mixed units) - new dict with o plus p_abs, p_h, t_h, u and t_pd shape (M, L), drop_avg, thru_avg and reloma shape (M, L), drop_other_w shape (M,) - type dict
        tg = np.asarray(t_grid, dtype=float)
        # z is this ring's DC thermal gains in K/W, keyed by source then observer.
        z = self.z
        # CW has no level 1, so its probability is zero.
        rho_ = 0.0 if v_hi is None else float(rho)
        # copy o so the caller's dict is unchanged.
        o = dict(o)
        extra = np.broadcast_to(np.asarray(p_abs_extra, dtype=float), tg.shape)
        # P_abs(T) = P_in [rho A_1(T) + (1 - rho) A_0(T)] + P_abs_extra.
        p_abs = p_in_w * (rho_ * o["abs1"] + (1.0 - rho_) * o["abs0"]) + extra[:, None]
        o["drop_other_w"] = np.array(np.broadcast_to(np.asarray(p_drop_extra, dtype=float), tg.shape))
        # P_h(T) = (T - T_base - Z_or P_abs - Z_jr P_j - Z_dr P_d - agg_r) / Z_hr.
        p_h = (tg[:, None] - t_base - z["or"] * p_abs - z["jr"] * p_j - z["dr"] * p_d - agg_r) / z["hr"]
        # T_H(T) = T_base + Z_hh P_h + Z_oh P_abs + Z_jh P_j + Z_dh P_d + agg_h.
        t_h = t_base + z["hh"] * p_h + z["oh"] * p_abs + z["jh"] * p_j + z["dh"] * p_d + agg_h
        # u inverts the driver law at R(T_H) - drop_avg and thru_avg are level averages, reloma is |T1 - T0|.
        # the PD observer temperature sums this ring's heat sources through the Z_*p gains, without the aggressor.
        o.update(p_abs=p_abs, p_h=p_h, t_h=t_h, u=self.physics_u_from_power(p_h, t_h), rho=rho_,
                 drop_avg=rho_ * o["drop1"] + (1.0 - rho_) * o["drop0"],
                 thru_avg=rho_ * o["thru1"] + (1.0 - rho_) * o["thru0"],
                 reloma=np.abs(o["thru1"] - o["thru0"]),
                 t_pd=t_base + z["hp"] * p_h + z["op"] * p_abs + z["jp"] * p_j + z["dp"] * p_d)
        return o

    # select a steady lock point for an ideal settled controller.
    # return a LockPoint.
    # mode chooses the measured quantity - peak maximizes mean drop power, resonance puts the resonance on
    # the line, and oracle maximizes relOMA = |T1 - T0|.
    # half_max and fraction find a fraction of peak drop.
    # side='hot' selects the hotter flank, with the laser blue of resonance.
    # side='cold' selects the other.
    # stable_only restricts oracle to points stable at fixed drive.
    # it does not test heater feasibility.
    # modulate enables NRZ at the datapath swing around bias_v in V.
    # oracle requires modulate=True.
    # data_heat defaults to modulate.
    # order selects a resonance relative to design order 0.
    # 'first' uses the first order reached by heater-only acquisition from the heater-off temperature at this base temperature.
    # lines='own' uses the ring's line.
    # lines='all' includes all TX lines in heating and monitor drop power.
    # the fraction-of-peak locks then use total monitor drop power.
    # p_lines_w gives line powers (L,) in W at the ring.
    # None uses their chip-input powers.
    # agg_r and agg_h are aggressor rises in K.
    # n_grid samples span_linewidths linewidths on each side of resonance in ring-temperature units.
    def physics_lock(
        self: StaticRing,  # self = ring (mixed units) - selected ring's optics, thermal gains, driver and monitor - type StaticRing
        *,
        mode: str = "half_max",  # mode = rule (1) - peak, resonance, oracle, half_max or fraction lock rule - type str scalar
        lam: float | None = None,  # lam = lam (m) - laser wavelength, or None for the ring's line - type float scalar or None
        t_base: float,  # t_base = t_base (K) - stage temperature - type float scalar
        p_in_w: float,  # p_in_w = p_in_w (W) - own-line power at the ring - type float scalar
        bias_v: float = 0.0,  # bias_v = V_bias (V) - DC reverse bias, the NRZ centre when modulate is true - type float scalar
        modulate: bool = False,  # modulate = NRZ (1) - enable NRZ at the datapath swing around bias_v - type bool scalar
        rho: float = 0.5,  # rho = rho (1) - probability of NRZ level 1 - type float scalar
        data_heat: bool | None = None,  # data_heat = heat (1) - include junction and driver heat from data, or None to follow modulate - type bool | None
        fraction: float | None = None,  # fraction = f (1) - fraction of peak drop for mode fraction, or None for other modes - type float | None
        side: str = "hot",  # side = flank (1) - hot selects the hotter flank with the laser blue of resonance, cold the other - type str scalar
        stable_only: bool = True,  # stable_only = stable (1) - restrict oracle to points stable at fixed drive - type bool scalar
        n_grid: int = 2001,  # n_grid = samples (1) - ring-temperature grid points - type int scalar
        span_linewidths: float = 6.0,  # span_linewidths = span (1) - linewidths on each side of resonance covered by the grid - type float scalar
        agg_r: float = 0.0,  # agg_r = agg_r (K) - aggressor rise at the ring - type float scalar
        agg_h: float = 0.0,  # agg_h = agg_h (K) - aggressor rise at the heater resistor - type float scalar
        order: int | str = 0,  # order = order (1) - resonance order relative to design order 0, or first for the first order reached by heater-only acquisition - type int | str
        lines: str = "own",  # lines = lines (1) - own uses the ring's line, all includes every TX line in heating and monitor drop power - type str scalar
        p_lines_w: ArrayLike | None = None,  # p_lines_w = P_lines (W) - line powers at the ring, or None for their chip-input powers - type array-like, shape (number of lines,), or None
    ) -> LockPoint:  # return = lock (mixed units) - steady lock point of an ideal settled controller - type LockPoint
        # lam is the laser wavelength in m - the ring's own line unless given.
        lam = self.lam_line if lam is None else float(lam)
        # modulate enables NRZ at the datapath swing around bias_v.
        if modulate:
            v_lo, v_hi = self.physics_nrz_levels(bias_v)
        else:
            # without modulation the junction sits at bias_v with no level 1 (CW).
            v_lo, v_hi = float(bias_v), None
        # data_heat defaults to modulate.
        with_data_heat = modulate if data_heat is None else bool(data_heat)
        # CW passes v_lo as both levels, so the swing is zero.
        p_j, p_d = self.physics_data_heat(v_lo, v_hi if v_hi is not None else v_lo, enable=with_data_heat)
        # v_mid is the mean junction bias in V of the two levels - v_lo for CW.
        v_mid = 0.5 * (v_lo + (v_hi if v_hi is not None else v_lo))
        # 'first' uses the first order reached by heater-only acquisition from the heater-off temperature at this base temperature.
        if order == "first":
            # the heater-off ring temperature is T_base plus the data-heat rises Z_jr P_j + Z_dr P_d and the aggressor rise.
            order = self.helper_first_order(lam, v_mid, t_base + self.z["jr"] * p_j + self.z["dr"] * p_d + agg_r)
        t_res_k = self.solver_t_res(lam, v_mid, int(order))
        width_k = self.physics_linewidth_k(t_res_k)
        # n_grid samples span_linewidths linewidths on each side of resonance in ring-temperature units.
        tg = np.linspace(t_res_k - span_linewidths * width_k, t_res_k + span_linewidths * width_k, int(n_grid))
        state =self.physics_state_grid(lam, tg, t_base=t_base, p_in_w=p_in_w, v_lo=v_lo, v_hi=v_hi, rho=rho, p_j=p_j,
                                p_d=p_d, agg_r=agg_r, agg_h=agg_h, lines=lines, p_lines_w=p_lines_w)
        # the drop seen by the monitor (W) - own line, plus the other lines' leakage with lines='all'
        drop_w = p_in_w * state["drop_avg"][:, 0] + state["drop_other_w"]
        # level search on the per-unit own drop for lines='own' (works at P_in -> 0), on the monitor power otherwise
        # (unless no light reaches the ring at all)
        drop = state["drop_avg"][:, 0] if (lines == "own" or not np.max(drop_w) > 0.0) else drop_w
        # stable is true where required drive increases with ring temperature - this tests fixed-drive stability.
        du_dt = np.gradient(state["u"][:, 0], tg)
        stable = du_dt > 0
        i_peak = int(np.argmax(drop))
        # i - the fractional grid index of the lock point
        # i is set by the lock rule that mode names.
        # peak maximizes mean drop power.
        if mode == "peak":
            i = _helper_refine_argmax(drop, i_peak)
        elif mode == "resonance":
            # resonance puts the resonance on the line - interpolate the grid index at T_res.
            i = float(np.interp(t_res_k, tg, np.arange(tg.size)))
        elif mode in ("half_max", "fraction"):
            # half_max and fraction find a fraction of peak drop - f is that fraction, 0.5 for half_max.
            f = 0.5 if mode == "half_max" else float(fraction)
            # the lock level is the fraction f of the peak drop.
            level = f * drop[i_peak]
            # side='hot' selects the hotter flank, with the laser blue of resonance.
            if side == "hot":
                walk = np.arange(i_peak, tg.size)          # from the peak towards hotter ring temperatures
            else:
                # side='cold' walks from the peak towards colder ring temperatures.
                walk = np.arange(i_peak, -1, -1)
            # j is the grid index of the first walked sample at or below the lock level.
            j = walk[np.flatnonzero(drop[walk] <= level)]
            # the flank must fall to the lock level inside the grid.
            if j.size == 0:
                raise ValueError("the lock level is not reached inside the grid; widen span_linewidths")
            j = int(j[0])
            # k is the previous walked sample, still above the lock level.
            k = j - 1 if side == "hot" else j + 1
            # interpolate linearly between samples k and j to the fractional index where drop equals the level.
            i = k + (drop[k] - level) / (drop[k] - drop[j]) * (j - k)
        elif mode == "oracle":
            # oracle maximizes relOMA = |T1 - T0|, which needs two NRZ levels.
            if v_hi is None:
                raise ValueError("oracle lock needs modulate=True")
            reloma = state["reloma"][:, 0].copy()
            # stable_only restricts oracle to points stable at fixed drive.
            if stable_only:
                reloma[~stable] = -np.inf
            # with every point excluded there is no lock point to choose.
            if not np.any(np.isfinite(reloma)):
                raise ValueError("no stable operating point on the grid")
            i = _helper_refine_argmax(reloma, int(np.argmax(reloma)))
        else:
            # any other mode names no lock rule.
            raise ValueError(f"unknown lock mode {mode!r}")
        idx = np.arange(tg.size, dtype=float)
        # helper_at_lock reads a grid quantity at the fractional lock index i on the sample indices idx.
        helper_at_lock = functools.partial(_helper_value_at_index, i, idx)
        t_lock = helper_at_lock(tg)
        # p_lines holds every line's power at the ring - the chip-input powers unless p_lines_w is given.
        p_lines = self.p_lines_w if p_lines_w is None else np.asarray(p_lines_w, dtype=float)
        # p_bus_w is background input power at the ring - it includes all lines with lines='all'.
        p_bus = p_in_w + (float(np.sum(p_lines[self.other_lines])) if lines == "all" else 0.0)
        # detuning_m is the line wavelength minus the resonance at the lock temperature, order and mean bias.
        return LockPoint(mode=mode, order=int(order), t_ring_k=t_lock, t_res_k=t_res_k,
                         p_abs_w=helper_at_lock(state["p_abs"][:, 0]), p_drop_w=helper_at_lock(drop_w),
                         p_thru_w=p_in_w * helper_at_lock(state["thru_avg"][:, 0]), reloma=helper_at_lock(state["reloma"][:, 0]),
                         drop_peak_w=float(drop_w[i_peak]), p_j_w=p_j, p_d_w=p_d,
                         p_heater_w=helper_at_lock(state["p_h"][:, 0]), t_heater_k=helper_at_lock(state["t_h"][:, 0]),
                         u=helper_at_lock(state["u"][:, 0]), stable=bool(helper_at_lock(du_dt) > 0),
                         detuning_m=float(lam - (self.lam_res + self.solver_order_offset_m(int(order))
                                                 + self.physics_thermal_shift_m(t_lock) + self.physics_junction_shift_m(v_mid)[0])),
                         t_pd_k=helper_at_lock(state["t_pd"][:, 0]), p_drop_other_w=helper_at_lock(state["drop_other_w"]),
                         p_bus_w=p_bus)


# Cold round-trip phase at wavelength x minus the phase 2 pi (m + k) of order m + k.
# StaticRing.solver_order_offset_m finds the root of this error with brentq.
def _physics_order_phase_error(
    x: float,  # x = lambda (m) - wavelength - type float scalar
    ring: StaticRing,  # ring = ring (mixed units) - selected ring with its cold phase curve - type StaticRing
    m: int,  # m = m (1) - design order, the cold round-trip phase at lambda_res divided by 2 pi - type int scalar
    k: int,  # k = k (1) - resonance order offset from the design order, positive for bluer orders - type int scalar
) -> float:  # return = error (rad) - cold round-trip phase minus 2 pi (m + k) - type float scalar
    # order m + k sits where the cold round-trip phase equals 2 pi (m + k).
    return float(ring._physics_phase_at(x)[0]) - 2 * math.pi * (m + k)


# value of a grid quantity at the fractional grid index i, interpolated linearly.
# StaticRing.physics_lock reads every lock-point quantity this way.
# axes - G = ring-temperature grid points.
def _helper_value_at_index(
    i: float,  # i = i (samples) - fractional grid index of the lock point - type float scalar
    idx: NDArray[np.float64],  # idx = index (samples) - grid sample indices 0, 1, ..., G - 1 - type float64 ndarray, shape (G,)
    a: ArrayLike,  # a = quantity (quantity units) - value at each grid point - type array-like, shape (G,)
) -> float:  # return = value (quantity units) - the quantity at the fractional index i - type float scalar
    # interpolate linearly between the grid samples around the fractional index i.
    return float(np.interp(i, idx, np.asarray(a, dtype=float)))


# Free spectral range in wavelength at the cold resonance, lambda^2 FSR_Hz / c (m).
def _physics_fsr_m(
    ring: StaticRing,  # ring = ring (mixed units) - selected ring with its cold resonance and FSR in Hz - type StaticRing
) -> float:  # return = FSR (m) - free spectral range in wavelength at the cold resonance - type float scalar
    # FSR_lambda = lambda^2 FSR_Hz / c.
    return ring.lam_res ** 2 * ring.fsr_hz / C0
