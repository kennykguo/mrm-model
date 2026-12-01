# Evaluate one ring at the biases, temperatures and optical powers of a measurement.
from __future__ import annotations

import dataclasses
import math
import numpy as np
from scipy import optimize
from mrm.plant import electrical
from mrm.plant import optics
from mrm.plant import phase
from mrm.units import C0

from mrm.validation.measurements.buffers import _cache_plant, _helper_refine_argmax, _helper_writeable_full


# the static ring
# steady state of one locked ring in one world.
# mode names the rule in StaticRing.lock.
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
# see heat_balance for the temperature-based solve.
class StaticRing:

    def __init__(
        self: StaticRing,
        pp,
        *,
        b: int = 0,
        n: int = 0,
        topology: str = "add_drop",
        driver_law: str | None = None,
        _cache: dict | None = None,
    ) -> None:
        if topology not in ("add_drop", "all_pass"):
            raise ValueError(f"topology must be add_drop or all_pass, got {topology!r}")
        cache = _cache if _cache is not None else _cache_plant(pp)
        self.pp, self.b, self.n, self.topology = pp, int(b), int(n), topology
        # phase-model row of this ring (phase.RP_* columns) and the junction table of this world
        phase_params = cache["phase"]
        rp = np.array(phase_params.ring[self.b, self.n], dtype=float)
        if topology == "all_pass":
            rp[phase.RING_PARAMETER_COLUMN_DROP_POWER_COUPLING] = 0.0
        self.rp = rp
        table_row = phase_params.helper_junction_table_row(self.b)
        self.grid = phase_params.grid
        # (dneff, alpha_fca, capacitance, r_series) columns of the junction table, in the order phase.*_row expect
        self.junction_tables = (np.ascontiguousarray(phase_params.dneff[table_row]),
                                np.ascontiguousarray(phase_params.alpha_fca[table_row]),
                                np.ascontiguousarray(phase_params.capacitance[table_row]),
                                np.ascontiguousarray(phase_params.r_series[table_row]))
        rb = np.asarray(pp.optics.backscatter_rb[self.b, self.n])
        self.rb = rb if (rb.size and np.any(rb != 0)) else None      # backscatter of optics.physics_evaluate_exact_ring_response (None - off)
        # DC thermal gains of this ring's own sources - see the StaticRing source-observer keys
        sysm = pp.thermal.system
        G = cache["dc"][self.b]                                    # (O, S) K/W
        n = self.n

        def gain(
            obs,
            src,
        ) -> float:
            return float(G[obs, src]) if (obs >= 0 and src >= 0) else 0.0
        ring_obs, heater_obs = int(sysm.ring_obs[n]), int(sysm.heater_obs[n])
        pd_obs = int(sysm.pd_obs[n]) if sysm.pd_obs.size else -1
        heater_src, wg_src = int(sysm.heater_src[n]), int(sysm.wg_src[n])
        junction_src = int(sysm.junction_src[n]) if sysm.junction_src.size else -1
        driver_src = int(sysm.driver_src[n]) if sysm.driver_src.size else -1
        self.z = {"hr": gain(ring_obs, heater_src), "hh": gain(heater_obs, heater_src),
                  "or": gain(ring_obs, wg_src), "oh": gain(heater_obs, wg_src),
                  "jr": gain(ring_obs, junction_src), "jh": gain(heater_obs, junction_src),
                  "dr": gain(ring_obs, driver_src), "dh": gain(heater_obs, driver_src),
                  "hp": gain(pd_obs, heater_src), "op": gain(pd_obs, wg_src),
                  "jp": gain(pd_obs, junction_src), "dp": gain(pd_obs, driver_src)}
        if not self.z["hr"] > 0:
            raise ValueError("the thermal system has no heater -> ring path for this ring")
        # heater driver (realized DAC path of this ring) - law -1 is the bench voltage source (u = V)
        heater_hw = cache["heater"]
        law = int(np.asarray(heater_hw.law).reshape(-1)[self.b if heater_hw.law.size > 1 else 0])
        if driver_law is not None:
            law = -1 if driver_law == "bench_voltage" else electrical.DRIVER_LAWS[driver_law]
        self.law = law
        b_idx = self.b if heater_hw.r_cold_ohm.shape[0] > 1 else 0
        n_idx = self.n if heater_hw.r_cold_ohm.shape[1] > 1 else 0

        def heater_value(a) -> float:
            a = np.asarray(a, dtype=float)
            return float(a[b_idx if a.shape[0] > 1 else 0, n_idx if a.shape[1] > 1 else 0])
        self.r_cold_ohm = heater_value(heater_hw.r_cold_ohm)
        self.tcr_per_k = heater_value(heater_hw.tcr_per_k)
        self.tcr_ref_k = heater_value(heater_hw.tcr_ref_k)
        self.v_fs, self.i_fs, self.p_fs = (heater_value(heater_hw.v_full_scale_v),
                                           heater_value(heater_hw.i_full_scale_a),
                                           heater_value(heater_hw.p_full_scale_w))
        # driver output compliance (V) - electrical.solver_heater_power_row saturates as a voltage source there - a bench voltage source has none
        self.v_comp = math.inf if law == -1 else heater_value(heater_hw.compliance_v)
        self.bits = int(heater_hw.bits)
        bit_err = np.asarray(heater_hw.bit_err_lsb)
        self.bit_err_lsb = np.ascontiguousarray(
            bit_err[b_idx if bit_err.shape[0] > 1 else 0, n_idx if bit_err.shape[1] > 1 else 0][None, :])
        bow = np.asarray(heater_hw.inl_bow_lsb, dtype=float)
        self.inl_bow_lsb = np.array([bow[b_idx if bow.shape[0] > 1 else 0, n_idx if bow.shape[1] > 1 else 0]])
        self._dac_table = None
        # optics constants and the laser line of this ring
        opt = pp.optics
        self.lam_res = float(rp[phase.RING_PARAMETER_COLUMN_COLD_RESONANCE_WAVELENGTH])          # cold resonance (m)
        self.t_ref = float(rp[phase.RING_PARAMETER_COLUMN_REFERENCE_TEMPERATURE])              # its reference ring temperature (K)
        # thermo-optic slope - s(T) = s0 (1 + beta (T - T0)), s0 in m/K, beta in 1/K, T0 in K
        self.s0, self.beta, self.t0 = float(rp[phase.RING_PARAMETER_COLUMN_THERMAL_TUNING_SLOPE]), float(rp[phase.RING_PARAMETER_COLUMN_RELATIVE_THERMAL_TUNING_CURVATURE]), float(rp[phase.RING_PARAMETER_COLUMN_TUNING_EXPANSION_TEMPERATURE])
        self.q_loaded = float(np.asarray(opt.q_loaded)[self.b, self.n])
        self.fsr_hz = float(np.asarray(opt.fsr_hz)[self.b, self.n])
        self.line = int(np.asarray(pp.layout.ring_to_line)[self.n])
        self.lam_line = float(C0 / np.asarray(pp.laser.line_freq_hz)[self.b, self.line])
        input_transmission = float(np.asarray(pp.laser.input_transmission).reshape(-1)[
            self.b if pp.batch > 1 and np.size(pp.laser.input_transmission) > 1 else 0])
        self.p_line_w = float(np.asarray(pp.laser.power_w)[self.b, self.line]) * input_transmission
        # every TX line on the bus at its chip-input power.
        # in bank protocols the other lines leak into the drop monitor and heat the ring (the drop monitor sums every line and every order).
        # these are chip-input powers - the bank protocols (_bank_codes, bus_line_powers) apply the filtering by the rings upstream.
        tx_lines = [i for i, d_ in enumerate(pp.laser.direction) if d_ == "tx"] if len(pp.laser.direction) else \
            list(range(int(pp.n_lines)))
        self.other_lines = np.array([i for i in tx_lines if i != self.line], dtype=np.int64)
        self.lam_lines = C0 / np.asarray(pp.laser.line_freq_hz, dtype=float)[self.b]
        self.p_lines_w = np.asarray(pp.laser.power_w, dtype=float)[self.b] * input_transmission
        # data path - NRZ swing and level convention, and the junction and driver heat of the data
        datapath = pp.datapath
        self.swing_pp_v = float(np.asarray(datapath.swing_pp_v)[self.b, self.n])
        self.level_mode = int(np.asarray(datapath.level_convention).reshape(-1)[
            self.b if np.size(datapath.level_convention) > 1 else 0])
        self.bitrate_hz = float(np.asarray(datapath.bitrate_hz).reshape(-1)[
            self.b if np.size(datapath.bitrate_hz) > 1 else 0])
        td = np.asarray(datapath.transition_density).reshape(-1)
        td = float(td[self.b if td.size > 1 else 0])
        self.transition_density = td if math.isfinite(td) else 0.5
        # (driver output resistance ohm, driver static power W, driver energy per transition J)
        self._driver_heat_params = tuple(float(np.asarray(x).reshape(-1)[self.b if np.size(x) > 1 else 0])
                                         for x in (datapath.driver_output_resistance_ohm,
                                                   datapath.driver_static_power_w,
                                                   datapath.driver_energy_per_transition_j))
        self._monitor_hw = cache["monitor"]
        self.cache = cache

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
    def optics(
        self: StaticRing,
        lam,
        t_ring,
        t_heater=None,
        v_lo=0.0,
        v_hi=None,
    ) -> dict:
        lam = np.ascontiguousarray(np.atleast_1d(np.asarray(lam, dtype=float)))
        t_ring_k = np.ascontiguousarray(np.atleast_1d(np.asarray(t_ring, dtype=float)))
        M, L = t_ring_k.size, lam.size
        # use writable contiguous arrays because the compiled row functions require them
        t_heater_k = t_ring_k if t_heater is None else _helper_writeable_full(t_heater, (M,))
        v0 = _helper_writeable_full(v_lo, (M,))
        cw = v_hi is None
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
        exact0 = optics.physics_evaluate_exact_ring_response(out["phi0"], out["k2t"], out["k2d"], out["a0"], out["trt"], rb=self.rb)
        res = {"thru0": np.abs(exact0.thru) ** 2, "drop0": np.abs(exact0.drop) ** 2, "loss0": exact0.p_loss}
        res["abs0"] = out["e0"] * res["loss0"]
        if cw:
            for k in ("thru", "drop", "loss", "abs"):
                res[k + "1"] = res[k + "0"]
        else:
            exact1 = optics.physics_evaluate_exact_ring_response(out["phi1"], out["k2t"], out["k2d"], out["a1"], out["trt"], rb=self.rb)
            res.update(thru1=np.abs(exact1.thru) ** 2, drop1=np.abs(exact1.drop) ** 2, loss1=exact1.p_loss)
            res["abs1"] = out["e1"] * res["loss1"]
        res.update(shift=out["shift"], cj=out["cj"], rs=out["rs"], k2t=out["k2t"], k2d=out["k2d"], a0=out["a0"],
                   trt=out["trt"], flags=out["flags"])
        return res

    # resonance shift (m) of the junction alone at reverse bias v (V), relative to the reference bias.
    def junction_shift_m(
        self: StaticRing,
        v,
    ) -> np.ndarray:
        v = np.ascontiguousarray(np.atleast_1d(np.asarray(v, dtype=float)))
        M = v.size
        rp = _helper_writeable_full(self.rp, (M, phase.RING_PARAMETER_COLUMN_COUNT))
        shift_m, fca_loss, c_j, r_s = (np.zeros(M) for _ in range(4))
        flags = np.zeros(M, np.int8)
        dn_tab, al_tab, c_tab, rs_tab = self.junction_tables
        phase.physics_evaluate_ring_resonance_shifts(rp, np.full(M, self.t_ref), v, self.grid, dn_tab, al_tab, c_tab, rs_tab, shift_m,
                                  fca_loss, c_j, r_s, flags)
        return shift_m

    # integrate the thermo-optic slope from T_ref to ring temperature t_k (K).
    # return shift in m.
    # s(T) = s0 (1 + beta (T - T0)).
    # its integral is shift = s0 [(T - T_ref) + beta/2 ((T - T0)^2 - (T_ref - T0)^2)].
    # s0 is in m/K, beta in 1/K, and T_ref and T0 in K.
    def thermal_shift_m(
        self: StaticRing,
        t_k,
    ) -> np.ndarray:
        t = np.asarray(t_k, dtype=float)
        return self.s0 * ((t - self.t_ref) + 0.5 * self.beta * ((t - self.t0) ** 2 - (self.t_ref - self.t0) ** 2))

    # dlambda/dT (m/K) at ring temperature t_k (K) - s0 (1 + beta (T - T0)).
    def s_at(
        self: StaticRing,
        t_k,
    ) -> np.ndarray:
        return self.s0 * (1.0 + self.beta * (np.asarray(t_k, dtype=float) - self.t0))

    # invert thermal_shift_m.
    # return the ring temperature in K for a shift of shift_m in m.
    def t_for_shift(
        self: StaticRing,
        shift_m,
    ) -> np.ndarray:
        from mrm.scenarios.calibrate import solver_ring_rise_from_shift
        d = np.asarray(shift_m, dtype=float)
        return self.t_ref + solver_ring_rise_from_shift(d, s0_m_per_k=self.s0, beta_per_k=self.beta, t_ref_k=self.t0,
                                                t_base_k=self.t_ref)

    # round-trip phase (rad) of the cold phase curve (T_ref, reference bias) at wavelengths x (L,) in m.
    def _phase_at(
        self: StaticRing,
        x,
    ) -> np.ndarray:
        x = np.ascontiguousarray(np.atleast_1d(np.asarray(x, dtype=float)))
        rp = np.ascontiguousarray(self.rp[None, :])
        level_outs = [np.zeros((1, x.size)) for _ in range(9)]       # phi0 first (see optics())
        pair_outs = [np.zeros((1, 2)) for _ in range(3)]             # shift, cj, rs
        v_ref = np.array([self.rp[phase.RING_PARAMETER_COLUMN_REFERENCE_REVERSE_BIAS]])
        phase.physics_evaluate_ring_optical_inputs(rp, x, np.array([self.t_ref]), np.array([self.t_ref]), v_ref, v_ref, self.grid,
                              *self.junction_tables, *level_outs, *pair_outs, np.zeros(1, np.int8))
        return level_outs[0][0]

    # Cold position of order m + k minus the cold resonance lambda_res (m), with m the design order.
    # k > 0 are bluer orders.
    # the positions come from the phase model's cold phase curve - the whole comb then translates rigidly with temperature and bias.
    def order_offset_m(
        self: StaticRing,
        k: int = 0,
    ) -> float:
        k = int(k)
        if k == 0:
            return 0.0
        cache = self.__dict__.setdefault("_orders", {})
        if k not in cache:
            m = round(float(self._phase_at(self.lam_res)[0]) / (2 * math.pi))      # design order
            fsr = _fsr_m(self)
            guess = self.lam_res - k * fsr

            def phase_error(x) -> float:
                return float(self._phase_at(x)[0]) - 2 * math.pi * (m + k)
            cache[k] = optimize.brentq(phase_error, guess - 0.4 * fsr, guess + 0.4 * fsr, xtol=1e-16) - self.lam_res
        return cache[k]

    # Ring temperature (K) at which order m + k (m - the order of the cold resonance) sits exactly at `lam` (m) with the junction at v (V).
    def t_res(
        self: StaticRing,
        lam,
        v=0.0,
        k: int = 0,
    ) -> float:
        return float(self.t_for_shift(lam - self.lam_res - self.order_offset_m(k)
                                      - float(self.junction_shift_m(v)[0])))

    # the order k that a heater-only acquisition locks (a ramp from code 0, as in PAT-3).
    # it is the order whose resonance reaches `lam` at the lowest ring temperature not below `t_floor` (K - the ring with the heater off - default T_ref).
    def first_order(
        self: StaticRing,
        lam,
        v=0.0,
        t_floor: float | None = None,
        k_range=range(-3, 4),
    ) -> int:
        t_floor_k = self.t_ref if t_floor is None else float(t_floor)
        best_t, best_k = math.inf, 0
        for k in k_range:
            try:
                t = self.t_res(lam, v, k)
            except ValueError:
                continue
            if t >= t_floor_k and t < best_t:
                best_t, best_k = t, k
        return best_k

    # the loaded linewidth (FWHM) in ring-temperature units, lambda/Q_L / s(T) (K).
    def linewidth_k(
        self: StaticRing,
        t_k=None,
    ) -> float:
        t = self.t_ref if t_k is None else t_k
        return float(self.lam_res / self.q_loaded / self.s_at(t))

    # heater
    # Heater resistance (ohm) at heater-resistor temperature t_h (K) - R0 (1 + alpha (T_H - T_R0)).
    def _r_heater(
        self: StaticRing,
        t_h,
    ):
        return self.r_cold_ohm * (1.0 + self.tcr_per_k * (np.asarray(t_h, dtype=float) - self.tcr_ref_k))

    # Normalized drive u that delivers heater power p_w (W) at heater-resistor temperature t_h (K).
    # this is the inverse driver law, continued as an odd function for p < 0 so that roots stay bracketed.
    # bench_voltage - u is the voltage in V.
    def u_from_power(
        self: StaticRing,
        p_w,
        t_h,
    ) -> np.ndarray:
        p = np.asarray(p_w, dtype=float)
        r = self._r_heater(t_h)
        sign_p = np.sign(p)
        abs_p = np.abs(p)
        if self.law in (electrical.LAW_VOLTAGE, -1):
            full_scale = 1.0 if self.law == -1 else self.v_fs
            return sign_p * np.sqrt(abs_p * r) / full_scale
        if self.law == electrical.LAW_CURRENT:
            return sign_p * np.sqrt(abs_p / r) / self.i_fs
        if self.law == electrical.LAW_POWER:
            return p / self.p_fs
        raise ValueError(f"unknown heater drive law {self.law}")

    # Heater power (W) at drive u, with the TCR solved implicitly (electrical.solver_static_heater_balance).
    # t_pre_k - the heater-resistor temperature without this heater's own power (K).
    # g_self - the heater's own thermal gain (K/W - default Z_hh).
    # the driver's output compliance is applied as in the plant (electrical.solver_heater_power_row).
    def power_from_u(
        self: StaticRing,
        u,
        t_pre_k,
        g_self=None,
    ) -> np.ndarray:
        u = np.atleast_1d(np.asarray(u, dtype=float))
        if self.law == -1:
            law, v_full_scale = electrical.LAW_VOLTAGE, 1.0
        else:
            law, v_full_scale = self.law, self.v_fs
        res = electrical.solver_static_heater_balance(drive_frac=u, law=law, v_full_scale_v=v_full_scale,
                                             i_full_scale_a=self.i_fs, p_full_scale_w=self.p_fs,
                                             compliance_v=self.v_comp, r_cold_ohm=self.r_cold_ohm,
                                             tcr_per_k=self.tcr_per_k,
                                             r_th_heater_k_per_w=self.z["hh"] if g_self is None else g_self,
                                             t_base_minus_ref_k=np.asarray(t_pre_k, dtype=float) - self.tcr_ref_k)
        return res["p_w"]

    # True where heater power p_w (W) at heater-resistor temperature t_h (K) needs no more than the driver's compliance voltage - V = sqrt(P R(T_H)) <= V_comp (the inverse law u_from_power ignores compliance).
    def compliance_ok(
        self: StaticRing,
        p_w,
        t_h,
    ) -> np.ndarray:
        p = np.maximum(np.asarray(p_w, dtype=float), 0.0)
        return np.sqrt(p * self._r_heater(t_h)) <= self.v_comp * (1.0 + 1e-12)

    # (codes, u, monotone envelope of u) of every DAC code through the realized DAC transfer (cached).
    def _dac_transfer(self: StaticRing):
        if self._dac_table is None:
            if self.law == -1:
                raise ValueError("bench_voltage has no DAC codes")
            codes = np.arange(1 << self.bits, dtype=np.int64)
            u = np.empty(codes.size)
            electrical.physics_heater_drive_target_row(codes, self.bits, self.bit_err_lsb,
                                         self.inl_bow_lsb, u)
            self._dac_table = (codes.astype(float), u, np.maximum.accumulate(u))
        return self._dac_table

    # Normalized drive of DAC codes through the realized DAC transfer (bit errors and INL bow included).
    def code_to_u(
        self: StaticRing,
        code,
    ) -> np.ndarray:
        codes, u, _ = self._dac_transfer()
        return np.interp(np.asarray(code, dtype=float), codes, u)

    # Inverse DAC transfer (fractional code, linear between codes - monotone envelope where DNL bends it).
    def u_to_code(
        self: StaticRing,
        u,
    ) -> np.ndarray:
        codes, _, u_monotone = self._dac_transfer()
        return np.interp(np.asarray(u, dtype=float), u_monotone, codes)

    # junction and data
    # (v_lo, v_hi) in V - the NRZ levels at DC bias bias_v (electrical.physics_binary_voltage_levels_row - level 1 = v_hi).
    def nrz_levels(
        self: StaticRing,
        bias_v: float,
        swing_scale: float = 1.0,
    ) -> tuple[
        float,
        float,
    ]:
        lo, hi, flags = np.zeros(1), np.zeros(1), np.zeros(1, np.int8)
        electrical.physics_binary_voltage_levels_row(np.array([float(bias_v)]), np.array([self.swing_pp_v * swing_scale]),
                                  self.level_mode, electrical.JUNCTION_GRID_V_MIN, electrical.JUNCTION_GRID_V_MAX,
                                  lo, hi, flags)
        return (
            float(lo[0]),
            float(hi[0]),
        )

    # (P_j, P_d) in W - the junction CV^2 heat and the driver heat of random NRZ data at the levels v_lo, v_hi.
    def data_heat(
        self: StaticRing,
        v_lo: float,
        v_hi: float,
        *,
        enable: bool = True,
    ) -> tuple[
        float,
        float,
    ]:
        if not enable:
            return (
                0.0,
                0.0,
            )
        grid = self.grid
        c_tab = self.junction_tables[2]                  # capacitance column
        c_eff_f = np.zeros(1)
        electrical.physics_effective_swing_capacitance_row(np.array([v_lo]), np.array([v_hi]), grid, c_tab,
                                                  np.array([self.rp[phase.RING_PARAMETER_COLUMN_JUNCTION_FILL_FRACTION]]),
                                                  np.array([self.rp[phase.RING_PARAMETER_COLUMN_ROUND_TRIP_LENGTH]]), c_eff_f)
        o = self.optics(self.lam_line, [self.t_ref], None, v_lo, v_hi)
        r_s = 0.5 * float(o["rs"][0, 0] + o["rs"][0, 1])     # series resistance, mean of the two levels (ohm)
        p_j, p_d = np.zeros(1), np.zeros(1)
        r_drv, p_static, e_transition = self._driver_heat_params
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
    def monitor_current_a(
        self: StaticRing,
        p_drop_w,
        p_bus_w=0.0,
        t_pd_k=None,
    ) -> np.ndarray:
        hw = self._monitor_hw
        p = np.atleast_1d(np.asarray(p_drop_w, dtype=float))
        out = np.empty(p.shape)
        for i, p_drop in enumerate(p.ravel()):
            p_drop_bn = np.zeros((hw.B, hw.N))
            p_drop_bn[self.b, self.n] = p_drop
            p_bus_bn = np.zeros((hw.B, hw.N))
            p_bus_bn[self.b, self.n] = float(np.asarray(p_bus_w).ravel()[i if np.size(p_bus_w) > 1 else 0])
            t = None
            if t_pd_k is not None:
                t = np.full((hw.B, hw.N), float(np.asarray(t_pd_k).ravel()[i if np.size(t_pd_k) > 1 else 0]))
            i_signal, i_dark = hw.physics_signal_and_dark_currents(p_drop_bn, p_bus_bn, t)
            out.ravel()[i] = i_signal[self.b, self.n] + i_dark[self.b, self.n]
        return out

    # static states
    # (absorbed heat, drop power) in W, each (M,), from every TX line except the ring's own.
    # Evaluated on the ring-temperature grid t_grid (M,) in K, as the level average for NRZ.
    # `p_lines_w` (L,) - the line powers at this ring (W - default - the chip-input powers, that is no upstream filtering - `_bank_codes` passes the bus-filtered ones).
    # every order of the ring counts (the exact ring is periodic), so a neighbouring order near another line (BND-1, the adjacent-order bound) shows up here.
    def other_lines_terms(
        self: StaticRing,
        t_grid,
        t_heater=None,
        v_lo: float = 0.0,
        v_hi: float | None = None,
        rho: float = 0.5,
        p_lines_w=None,
    ) -> tuple[
        np.ndarray,
        np.ndarray,
    ]:
        tg = np.atleast_1d(np.asarray(t_grid, dtype=float))
        if self.other_lines.size == 0:
            return (
                np.zeros(tg.size),
                np.zeros(tg.size),
            )
        other = self.other_lines
        o = self.optics(self.lam_lines[other], tg, t_heater, v_lo, v_hi)
        rho_ = 0.0 if v_hi is None else float(rho)
        p = (self.p_lines_w if p_lines_w is None else np.asarray(p_lines_w, dtype=float))[other]
        p_abs_w = (rho_ * o["abs1"] + (1.0 - rho_) * o["abs0"]) @ p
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
    def state_grid(
        self: StaticRing,
        lam,
        t_grid,
        *,
        t_base: float,  # t_base = t_base (K) - stage temperature - type float scalar
        p_in_w: float,  # p_in_w = p_in_w (W) - probe-line power at the ring - type float scalar
        v_lo: float = 0.0,
        v_hi: float | None = None,
        rho: float = 0.5,  # rho = rho (1) - the probability of NRZ level 1 - type float scalar
        p_j: float = 0.0,
        p_d: float = 0.0,
        agg_r: float = 0.0,
        agg_h: float = 0.0,
        heater_loss_passes: int = 2,
        lines: str = "own",
        p_lines_w=None,
    ) -> dict:
        if lines not in ("own", "all"):
            raise ValueError(f"lines must be 'own' or 'all', got {lines!r}")
        tg = np.asarray(t_grid, dtype=float)
        lam = np.atleast_1d(np.asarray(lam, dtype=float))
        kw = dict(t_base=t_base, p_in_w=p_in_w, v_lo=v_lo, v_hi=v_hi, rho=rho, p_j=p_j, p_d=p_d, agg_r=agg_r,
                  agg_h=agg_h)
        if self.rp[phase.RING_PARAMETER_COLUMN_LOG_LOSS_HEATER_TEMPERATURE_DERIVATIVE] == 0.0:
            extra = self.other_lines_terms(tg, None, v_lo, v_hi, rho, p_lines_w) if lines == "all" else (0.0, 0.0)
            return self.heat_balance(self.optics(lam, tg, None, v_lo, v_hi), tg, p_abs_extra=extra[0],
                                     p_drop_extra=extra[1], **kw)
        if lam.size > 1:                     # the heater temperature differs per wavelength - one column at a time
            cols = [self.state_grid(lam[i:i + 1], tg, heater_loss_passes=heater_loss_passes, lines=lines,
                                    p_lines_w=p_lines_w, **kw) for i in range(lam.size)]
            out = {}
            for k, v in cols[0].items():
                out[k] = (np.concatenate([c[k] for c in cols], axis=1) if isinstance(v, np.ndarray) and v.ndim == 2
                          and v.shape[1] == 1 else v)
            return out
        z = self.z
        t_h = tg + (z["hh"] / z["hr"] - 1.0) * (tg - t_base)          # first guess - heater-only ratio
        for _ in range(max(1, int(heater_loss_passes))):
            extra = self.other_lines_terms(tg, t_h, v_lo, v_hi, rho, p_lines_w) if lines == "all" else (0.0, 0.0)
            o = self.heat_balance(self.optics(lam, tg, t_h, v_lo, v_hi), tg, p_abs_extra=extra[0],
                                  p_drop_extra=extra[1], **kw)
            t_h = o["t_h"][:, 0]
        return o

    # find the heater power and drive that sustain each ring temperature in t_grid (M,) in K.
    # o contains optics from optics or state_grid.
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
    # u_from_power inverts the driver law at R(T_H) = R0 (1 + alpha (T_H - T_R0)).
    # R0 is cold resistance in ohm, alpha is TCR in 1/K and T_R0 is its reference temperature in K.
    # for voltage drive u = sqrt(P_h R) / V_FS.
    # for current drive u = sqrt(P_h / R) / I_FS.
    # for power drive u = P_h / P_FS.
    def heat_balance(
        self: StaticRing,
        o: dict,
        t_grid,
        *,
        t_base: float,
        p_in_w: float,
        v_lo: float = 0.0,
        v_hi: float | None = None,
        rho: float = 0.5,
        p_j: float = 0.0,
        p_d: float = 0.0,
        agg_r: float = 0.0,
        agg_h: float = 0.0,
        p_abs_extra=0.0,
        p_drop_extra=0.0,
    ) -> dict:
        tg = np.asarray(t_grid, dtype=float)
        z = self.z
        rho_ = 0.0 if v_hi is None else float(rho)
        o = dict(o)
        extra = np.broadcast_to(np.asarray(p_abs_extra, dtype=float), tg.shape)
        p_abs = p_in_w * (rho_ * o["abs1"] + (1.0 - rho_) * o["abs0"]) + extra[:, None]
        o["drop_other_w"] = np.array(np.broadcast_to(np.asarray(p_drop_extra, dtype=float), tg.shape))
        p_h = (tg[:, None] - t_base - z["or"] * p_abs - z["jr"] * p_j - z["dr"] * p_d - agg_r) / z["hr"]
        t_h = t_base + z["hh"] * p_h + z["oh"] * p_abs + z["jh"] * p_j + z["dh"] * p_d + agg_h
        o.update(p_abs=p_abs, p_h=p_h, t_h=t_h, u=self.u_from_power(p_h, t_h), rho=rho_,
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
    def lock(
        self: StaticRing,
        *,
        mode: str = "half_max",
        lam: float | None = None,  # lam = lam (m) - laser wavelength, or None for the ring's line - type float scalar or None
        t_base: float,  # t_base = t_base (K) - stage temperature - type float scalar
        p_in_w: float,  # p_in_w = p_in_w (W) - own-line power at the ring - type float scalar
        bias_v: float = 0.0,
        modulate: bool = False,
        rho: float = 0.5,
        data_heat: bool | None = None,
        fraction: float | None = None,
        side: str = "hot",
        stable_only: bool = True,
        n_grid: int = 2001,
        span_linewidths: float = 6.0,
        agg_r: float = 0.0,
        agg_h: float = 0.0,
        order: int | str = 0,
        lines: str = "own",
        p_lines_w=None,
    ) -> LockPoint:
        lam = self.lam_line if lam is None else float(lam)
        if modulate:
            v_lo, v_hi = self.nrz_levels(bias_v)
        else:
            v_lo, v_hi = float(bias_v), None
        with_data_heat = modulate if data_heat is None else bool(data_heat)
        p_j, p_d = self.data_heat(v_lo, v_hi if v_hi is not None else v_lo, enable=with_data_heat)
        v_mid = 0.5 * (v_lo + (v_hi if v_hi is not None else v_lo))
        if order == "first":
            order = self.first_order(lam, v_mid, t_base + self.z["jr"] * p_j + self.z["dr"] * p_d + agg_r)
        t_res_k = self.t_res(lam, v_mid, int(order))
        width_k = self.linewidth_k(t_res_k)
        tg = np.linspace(t_res_k - span_linewidths * width_k, t_res_k + span_linewidths * width_k, int(n_grid))
        state = self.state_grid(lam, tg, t_base=t_base, p_in_w=p_in_w, v_lo=v_lo, v_hi=v_hi, rho=rho, p_j=p_j,
                                p_d=p_d, agg_r=agg_r, agg_h=agg_h, lines=lines, p_lines_w=p_lines_w)
        # the drop seen by the monitor (W) - own line, plus the other lines' leakage with lines='all'
        drop_w = p_in_w * state["drop_avg"][:, 0] + state["drop_other_w"]
        # level search on the per-unit own drop for lines='own' (works at P_in -> 0), on the monitor power otherwise
        # (unless no light reaches the ring at all)
        drop = state["drop_avg"][:, 0] if (lines == "own" or not np.max(drop_w) > 0.0) else drop_w
        du_dt = np.gradient(state["u"][:, 0], tg)
        stable = du_dt > 0
        i_peak = int(np.argmax(drop))
        # i - the fractional grid index of the lock point
        if mode == "peak":
            i = _helper_refine_argmax(tg, drop, i_peak)
        elif mode == "resonance":
            i = float(np.interp(t_res_k, tg, np.arange(tg.size)))
        elif mode in ("half_max", "fraction"):
            f = 0.5 if mode == "half_max" else float(fraction)
            level = f * drop[i_peak]
            if side == "hot":
                walk = np.arange(i_peak, tg.size)          # from the peak towards hotter ring temperatures
            else:
                walk = np.arange(i_peak, -1, -1)
            j = walk[np.flatnonzero(drop[walk] <= level)]
            if j.size == 0:
                raise ValueError("the lock level is not reached inside the grid; widen span_linewidths")
            j = int(j[0])
            k = j - 1 if side == "hot" else j + 1
            i = k + (drop[k] - level) / (drop[k] - drop[j]) * (j - k)
        elif mode == "oracle":
            if v_hi is None:
                raise ValueError("oracle lock needs modulate=True")
            reloma = state["reloma"][:, 0].copy()
            if stable_only:
                reloma[~stable] = -np.inf
            if not np.any(np.isfinite(reloma)):
                raise ValueError("no stable operating point on the grid")
            i = _helper_refine_argmax(tg, reloma, int(np.argmax(reloma)))
        else:
            raise ValueError(f"unknown lock mode {mode!r}")
        idx = np.arange(tg.size, dtype=float)

        def at_lock(a) -> float:
            return float(np.interp(i, idx, np.asarray(a, dtype=float)))
        t_lock = at_lock(tg)
        p_lines = self.p_lines_w if p_lines_w is None else np.asarray(p_lines_w, dtype=float)
        p_bus = p_in_w + (float(np.sum(p_lines[self.other_lines])) if lines == "all" else 0.0)
        return LockPoint(mode=mode, order=int(order), t_ring_k=t_lock, t_res_k=t_res_k,
                         p_abs_w=at_lock(state["p_abs"][:, 0]), p_drop_w=at_lock(drop_w),
                         p_thru_w=p_in_w * at_lock(state["thru_avg"][:, 0]), reloma=at_lock(state["reloma"][:, 0]),
                         drop_peak_w=float(drop_w[i_peak]), p_j_w=p_j, p_d_w=p_d,
                         p_heater_w=at_lock(state["p_h"][:, 0]), t_heater_k=at_lock(state["t_h"][:, 0]),
                         u=at_lock(state["u"][:, 0]), stable=bool(at_lock(du_dt) > 0),
                         detuning_m=float(lam - (self.lam_res + self.order_offset_m(int(order))
                                                 + self.thermal_shift_m(t_lock) + self.junction_shift_m(v_mid)[0])),
                         t_pd_k=at_lock(state["t_pd"][:, 0]), p_drop_other_w=at_lock(state["drop_other_w"]),
                         p_bus_w=p_bus)


# Free spectral range in wavelength at the cold resonance, lambda^2 FSR_Hz / c (m).
def _fsr_m(ring: StaticRing) -> float:
    return ring.lam_res ** 2 * ring.fsr_hz / C0
