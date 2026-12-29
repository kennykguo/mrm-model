# Construct and run a heater-driver bank.
from __future__ import annotations

from typing import Any
from numpy.typing import ArrayLike
from numpy.typing import NDArray
from typing import NamedTuple
from mrm.params.realize import PlantParams
from dataclasses import dataclass
import numpy as np
from mrm.plant.drive.constants import (
    DRIVER_LAWS, LAW_POWER, _NEVER,
)
from mrm.plant.drive.heater_step import (
    physics_heater_bank_tick,
)
from mrm.plant.drive.operating_point import (
    physics_dac_bit_weight_errors,
)
from mrm.plant.drive.packing import (
    helper_update_period_ticks, helper_whole_delay_ticks, packing_dac_bit_errors, packing_ring_parameters,
    packing_world_parameters, validation_driver_full_scales,
)
from mrm.plant.drive.registers import (
    packing_optional_driver_limit, physics_heater_drive_target_row,
)


# Parameters of the heater actuator path for B worlds and N rings, SI, already realized (no sampling here).
# every array broadcasts over (B, N) as described in heater_bank_step.
# build with `HeaterDriverParams.build`.
# bits - DAC code width (16 - the LIGHTMATTER_2026 codes exceed 2^15, inferred, docs/research/01_LIGHTMATTER_PUBLIC.md section 2.4).
# the patent does not identify that driver law.
# slew_u_per_s is code slew divided by the full-scale code.
@dataclass
class HeaterDriverParams:

    dt_s: float                 # plant tick, s
    law: np.ndarray             # (B,) int64 driver law per world (LAW_*)
    bits: int                   # DAC code width
    code_lo: int                # register clamp range, codes
    code_hi: int
    bit_err_lsb: np.ndarray     # (Bx, Nx, K) bit-weight errors of the DAC that the law uses, LSB of that DAC
    inl_bow_lsb: np.ndarray     # (Bx, Nx) smooth INL bow, LSB
    latency_ticks: np.ndarray   # (B,) int64 DAC latency (and the thermal transport delay), ticks
    fifo_depth: int             # latency FIFO slots (>= largest latency + 1)
    min_update_ticks: int       # ticks between register writes (maximum update rate)
    slew_u_per_s: np.ndarray    # slew limit, normalized drive per s (inf = none)
    settle_tau_s: np.ndarray    # settle time constant, s (0 = none)
    r_cold_ohm: np.ndarray      # heater resistance at tcr_ref_k, ohm
    tcr_per_k: np.ndarray       # heater TCR alpha, 1/K
    tcr_ref_k: np.ndarray       # temperature at which R = r_cold_ohm, K
    v_full_scale_v: np.ndarray  # full-scale voltage (voltage drive), V
    i_full_scale_a: np.ndarray  # full-scale current (current), A
    p_full_scale_w: np.ndarray  # full-scale power (power), W
    compliance_v: np.ndarray    # driver compliance voltage, V (inf = none)
    supply_power_max_w: np.ndarray    # (B,) array heater supply power limit, W (inf = none)
    supply_current_max_a: np.ndarray  # (B,) array heater supply current limit, A (inf = none)
    B: int = 1
    N: int = 1

    # Full-scale code 2^bits - 1 (normalization of u) - the register clamp range is [code_lo, code_hi].
    @property
    def helper_full_scale_code(
        self: HeaterDriverParams,  # self = device (mixed units) - current heater drive configuration - type HeaterDriverParams
    ) -> (
        int  # return = c_FS (codes) - largest representable unsigned code - type int scalar
    ):
        # the all-ones word gives the greatest representable DAC code.
        return (1 << self.bits) - 1


    # build from SI values (scalars or arrays broadcastable to (B, N) - law/latency per world (B,)).
    # law - name or code, or a sequence of them per world.
    # code_min/code_max - register clamp range (default the full 0 .. 2^bits - 1).
    # Actuator limits come from the hardware, so the default is never the measured REF.heaterDacCodeRange.
    # slew_codes_per_s - inf = unlimited (the default for the same reason - never REF.heaterDacSlewCodesPerMs).
    # latency_s - DAC latency (whole ticks).
    # max_latency_s sizes the FIFO (defaults to the largest latency).
    # dac_max_update_hz - register update rate limit (inf = every tick).
    # Full scales that the chosen law does not use may stay inf - the law's own full scale must be finite (checked).
    # tcr_ref_k - temperature at which R = r_cold_ohm (default 298.15 K = 25 C, assumed - the LIGHTMATTER_2025 wafer maps of CAL-3, the heater P_FSR / V_FSR calibration target, are at 25 C - the preset key ring.heater.r_ref_temp_c overrides it).
    # axes - B = simulated worlds, K = DAC bit weights, N = rings or lanes.
    @classmethod
    def assembly_driver_parameters(
        cls: type[HeaterDriverParams],  # cls = record (1) - hardware configuration record type - type type[HeaterDriverParams]
        B: int,  # B = B (1) - number of independent simulated devices - type int scalar
        N: int,  # N = N (1) - rings per device - type int scalar
        dt_s: float,  # dt_s = dt (s) - duration of one plant tick - type float scalar
        *,
        law: str | int | ArrayLike = "voltage",  # law = law (1) - voltage, current or power drive law - type string, integer or array-like, broadcast to (B,)
        bits: int = 16,  # bits = n_bit (bits) - converter resolution - type int scalar
        r_cold_ohm: ArrayLike,  # r_cold_ohm = R_0 (ohm) - heater resistance at reference temperature - type array-like, broadcast to (B,N)
        tcr_per_k: ArrayLike,  # tcr_per_k = alpha_R (1/K) - heater resistance temperature coefficient - type array-like, broadcast to (B,N)
        tcr_ref_k: ArrayLike = 298.15,  # tcr_ref_k = T_0 (K) - reference temperature for resistance - type array-like, broadcast to (B,N)
        v_full_scale_v: ArrayLike = np.inf,  # v_full_scale_v = V_FS (V) - full-scale drive voltage - type array-like, broadcast to (B,N)
        i_full_scale_a: ArrayLike = np.inf,  # i_full_scale_a = I_FS (A) - full-scale drive current - type array-like, broadcast to (B,N)
        p_full_scale_w: ArrayLike = np.inf,  # p_full_scale_w = P_FS (W) - full-scale regulated power - type array-like, broadcast to (B,N)
        compliance_v: ArrayLike = np.inf,  # compliance_v = V_comp (V) - maximum driver compliance voltage - type array-like, broadcast to (B,N)
        code_min: int = 0,  # code_min = c_min (codes) - lower allowed command code - type int scalar
        code_max: int | None = None,  # code_max = c_max (codes) - upper allowed command code - type int scalar or None
        latency_s: ArrayLike = 0.0,  # latency_s = d (s) - hardware delay or queue allocation horizon - type array-like, broadcast to (B,)
        max_latency_s: ArrayLike | None = None,  # max_latency_s = d (s) - hardware delay or queue allocation horizon - type array-like, broadcast to (B,) or None
        dac_max_update_hz: float = np.inf,  # dac_max_update_hz = f_update (Hz) - maximum converter update rate - type float scalar
        slew_codes_per_s: ArrayLike = np.inf,  # slew_codes_per_s = dc/dt (codes/s) - maximum DAC slew in code units - type array-like, broadcast to (B,N)
        settle_tau_s: ArrayLike = 0.0,  # settle_tau_s = tau (s) - first-order analog settling time - type array-like, broadcast to (B,N)
        bit_err_lsb: ArrayLike | None = None,  # bit_err_lsb = epsilon_j (LSB) - DAC mismatch by bit with optional device and ring axes - type array-like, broadcast to (B,N,K) or None
        inl_bow_lsb: ArrayLike = 0.0,  # inl_bow_lsb = b_INL (LSB) - midscale endpoint-normalized transfer bow - type array-like, broadcast to (B,N)
        supply_power_max_w: float = np.inf,  # supply_power_max_w = P_max (W) - shared supply power limit - type float scalar
        supply_current_max_a: float = np.inf,  # supply_current_max_a = I_max (A) - shared supply current limit - type float scalar
    ) -> (
        HeaterDriverParams  # return = config (mixed units) - resolved converter transfers, hardware bounds and timing - type HeaterDriverParams
    ):
        laws = np.atleast_1d(np.asarray(law, dtype=object))
        # normalize named laws and numeric selectors into one compiled representation.
        law_codes = np.array([DRIVER_LAWS[x] if isinstance(x, str) else int(x) for x in laws], dtype=np.int64)
        law_codes = packing_world_parameters(law_codes, B, "law", np.int64)
        # reject selectors outside the available physical drive laws.
        if np.any((law_codes < 0) | (law_codes > LAW_POWER)):
            raise ValueError("law must be one of voltage, current, power")
        # keep the code width within the supported integer arithmetic.
        if not 1 <= bits <= 30:
            raise ValueError("bits must be in 1..30")
        lat = packing_world_parameters(helper_whole_delay_ticks(latency_s, dt_s, "ring.heater.latency_s"), B, "latency_s", np.int64)
        # retain every in-flight code plus the current write slot.
        depth = int(lat.max()) + 1
        # reserve any extra depth requested for future latency changes.
        if max_latency_s is not None:
            # convert the reserved physical delay to a queue depth in ticks.
            depth = max(depth, int(helper_whole_delay_ticks(max_latency_s, dt_s, "max_latency_s").max()) + 1)
        min_upd = helper_update_period_ticks(dac_max_update_hz, dt_s, "ring.heater.dac_max_update_hz")
        # an unsigned DAC has 2^bits codes starting at zero.
        full = (1 << bits) - 1
        # default to the full binary upper rail unless hardware imposes a smaller range.
        hi = full if code_max is None else int(code_max)
        # code limits must lie in increasing order within the representable range.
        if not 0 <= int(code_min) <= hi <= full:
            raise ValueError(f"need 0 <= code_min <= code_max <= {full}")
        v_fs = packing_ring_parameters(v_full_scale_v, B, N, "v_full_scale_v")
        i_fs = packing_ring_parameters(i_full_scale_a, B, N, "i_full_scale_a")
        # keep a separate power scale for devices using power regulation.
        p_fs = packing_ring_parameters(p_full_scale_w, B, N, "p_full_scale_w")
        validation_driver_full_scales(law_codes, B, N, v_fs, i_fs, p_fs)
        r0 = packing_ring_parameters(r_cold_ohm, B, N, "r_cold_ohm")
        # divide code slew by the full-scale code to get normalized drive slew per second.
        slew = packing_ring_parameters(np.asarray(slew_codes_per_s, dtype=np.float64) / full, B, N, "slew_codes_per_s")
        settle = packing_ring_parameters(settle_tau_s, B, N, "settle_tau_s")
        comp = packing_ring_parameters(compliance_v, B, N, "compliance_v")
        # positive resistance, slew and compliance keep the analog drive physically defined.
        if not (np.all(r0 > 0) and np.all(slew > 0) and np.all(settle >= 0) and np.all(comp > 0)):
            raise ValueError("need r_cold_ohm > 0, slew_codes_per_s > 0, settle_tau_s >= 0, compliance_v > 0")
        return cls(
            dt_s=float(dt_s), law=law_codes, bits=int(bits),
            code_lo=int(code_min), code_hi=hi,
            bit_err_lsb=packing_dac_bit_errors(bit_err_lsb, B, N, bits, "bit_err_lsb"),
            inl_bow_lsb=packing_ring_parameters(inl_bow_lsb, B, N, "inl_bow_lsb"), latency_ticks=lat, fifo_depth=depth,
            min_update_ticks=max(min_upd, 1), slew_u_per_s=slew, settle_tau_s=settle, r_cold_ohm=r0,
            tcr_per_k=packing_ring_parameters(tcr_per_k, B, N, "tcr_per_k"), tcr_ref_k=packing_ring_parameters(tcr_ref_k, B, N, "tcr_ref_k"),
            v_full_scale_v=v_fs, i_full_scale_a=i_fs, p_full_scale_w=p_fs, compliance_v=comp,
            supply_power_max_w=packing_world_parameters(supply_power_max_w, B, "supply_power_max_w"),
            supply_current_max_a=packing_world_parameters(supply_current_max_a, B, "supply_current_max_a"),
            B=int(B), N=int(N))


    # build from `mrm.params.realize` output (PlantParams - mrm/params/realization/properties.py).
    # r_cold_ohm has shape (B,N), tcr_per_k uses 1/K, and tcr_ref_k is heater.r_ref_temp_k (K).
    # missing full-scale limits map from NaN to infinity - check the selected law's own full scale.
    # other limits are compliance_v, code_min, code_max, slew_codes_per_s, settle_tau_s, and supply limits.
    # dac_max_update_hz comes from heater.max_update_hz.
    # latency_s = (timing.heater_latency_ticks + the thermal transport delay in whole ticks) * dt.
    # the thermal
    # system holds one heater-to-ring transport delay per world (ThermalSystem.transport_delay_s - the uncertainty set spans 0 to 2 us).
    # the heater FIFO applies it, so that delay has one owner.
    # it is rounded to the nearest
    # tick (pass transport_delay=False to leave it out).
    # scale each bit-weight mismatch draw by the specified DNL. the INL bow is
    # heater.inl_bow_u * dac_inl_lsb.
    # Keyword arguments override any `build` argument.
    # axes - B = simulated worlds.
    @classmethod
    def assembly_driver_from_plant(
        cls: type[HeaterDriverParams],  # cls = record (1) - hardware configuration record type - type type[HeaterDriverParams]
        pp: PlantParams,  # pp = device (mixed units) - realized plant parameters - type PlantParams
        *,
        transport_delay: bool = True,  # transport_delay = include_delay (1) - add the configured physical transport delay - type bool scalar
        max_latency_s: ArrayLike | None = None,  # max_latency_s = d (s) - hardware delay or queue allocation horizon - type array-like, broadcast to (B,) or None
        **overrides: Any,  # overrides = options (field units) - keyword settings for the selected hardware model - type Any
    ) -> (
        HeaterDriverParams  # return = config (mixed units) - resolved converter transfers, hardware bounds and timing - type HeaterDriverParams
    ):
        h, t = pp.heater, pp.timing
        B, N = int(pp.batch), int(pp.n_rings)
        dt = float(t.dt_s)
        law = np.asarray(h.driver_mode, dtype=np.int64).reshape(-1)
        bits = int(h.dac_bits)
        lat = np.asarray(t.heater_latency_ticks, dtype=np.int64).reshape(-1)
        # the thermal model supplies any extra heater transport delay.
        sysm = getattr(pp.thermal, "system", None)
        # thermal extraction can optionally contribute a measured transport delay.
        td = getattr(sysm, "transport_delay_s", None) if sysm is not None else None
        if transport_delay and td is not None:
            # add transport delay in whole ticks to the electrical command latency.
            lat = lat + np.rint(np.broadcast_to(np.asarray(td, dtype=float).reshape(-1), (B,)) / dt).astype(np.int64)
        # static unit mismatch draws become bit-weight errors at each DAC.
        z = np.asarray(h.dac_bit_err_z, dtype=float)
        dnl = np.broadcast_to(np.asarray(h.dac_dnl_lsb, dtype=float).reshape(-1), (B,))
        err = np.zeros((B, N, bits))
        for b in range(B):
            # positive DNL activates a mismatch realization while zero leaves ideal weights.
            if dnl[b] > 0.0:
                err[b] = physics_dac_bit_weight_errors(float(dnl[b]), bits, z[b, :, :bits])
        # multiply a signed normalized bow draw by the specified INL amplitude.
        bow = np.asarray(h.inl_bow_u, dtype=float) * np.asarray(h.dac_inl_lsb, dtype=float).reshape(-1, 1)

        # feed normalized SI values and calibrated nonlinearity into the hardware builder.
        kw = dict(law=law, bits=bits,
                  r_cold_ohm=np.asarray(h.r_cold_ohm, dtype=float),
                  tcr_per_k=np.asarray(h.tcr_per_k, dtype=float), tcr_ref_k=np.asarray(h.r_ref_temp_k, dtype=float),
                  v_full_scale_v=packing_optional_driver_limit(h.full_scale_v), i_full_scale_a=packing_optional_driver_limit(h.full_scale_a),
                  p_full_scale_w=packing_optional_driver_limit(h.full_scale_w), compliance_v=packing_optional_driver_limit(h.compliance_v), code_min=int(h.code_min),
                  code_max=int(h.code_max),
                  latency_s=lat * dt, max_latency_s=max_latency_s, dac_max_update_hz=float(h.max_update_hz),
                  slew_codes_per_s=np.asarray(h.slew_codes_per_s, dtype=float),
                  settle_tau_s=np.asarray(h.settle_tau_s, dtype=float), bit_err_lsb=err, inl_bow_lsb=bow,
                  supply_power_max_w=float(h.supply_power_max_w), supply_current_max_a=float(h.supply_current_max_a))
        kw.update(overrides)
        return cls.assembly_driver_parameters(B, N, dt, **kw)


# expose one heater tick's outputs, usually shaped (B, N).
# arrays are views of reusable bank buffers.
# copy an array to retain its value across later steps.
class HeaterTickOut(NamedTuple):
    p_w: np.ndarray            # heater electrical power, W (ROM source 'heater')
    v_v: np.ndarray            # heater voltage, V  (readback source)
    i_a: np.ndarray            # heater current, A  (readback source)
    r_ohm: np.ndarray          # heater resistance at the end of the tick, ohm
    u: np.ndarray              # tick-average normalized drive after slew/settle
    code_dac: np.ndarray       # code leaving the latency FIFO
    applied_codes: np.ndarray  # DAC register readback (latched value), int64
    flags: np.ndarray          # FLAG_* bitfield, int8
    supply_scale: np.ndarray   # (B,) supply droop factor (1 = no limit hit)


# State and stepping of the heater actuator path for (B, N) rings.
# Usage - -
# prm = HeaterDriverParams.assembly_driver_parameters(B, N, 1e-6, law="voltage", v_full_scale_v=1.6, r_cold_ohm=45.4, tcr_per_k=1e-3, tcr_ref_k=298.15, latency_s=2e-6)
# bank = HeaterBank(prm, initial_code=0)
# out = bank.physics_heater_tick(tick, cmd, cmd_valid, t_heater_pre_k, g_self_k_per_w)   # once per plant tick, in order
# t_heater_pre_k / g_self_k_per_w come from the thermal ROM's heater_resistor observer (see heater_power_row) -
# pass g_self = 0 and the current observer value for the explicit coupling.
class HeaterBank:

    # allocate heater command, analog and thermal interface state at the initial DAC code.
    # axes - B = simulated worlds, N = rings or lanes.
    def __init__(
        self: HeaterBank,  # self = device (mixed units) - current heater register and analog state - type HeaterBank
        params: HeaterDriverParams,  # params = config (mixed units) - configured actuator transfer and timing - type HeaterDriverParams
        initial_code: ArrayLike = 0,  # initial_code = c_init (codes) - initial register code - type array-like, broadcast to (B,N)
    ) -> (
        None  # return = None - initialize the heater registers, queue and analog state - type None
    ):
        actuator_params = self.p = params
        n_worlds, n_rings = actuator_params.B, actuator_params.N
        initial_codes = np.broadcast_to(np.asarray(initial_code, dtype=np.int64), (n_worlds, n_rings)).copy()
        initial_codes = np.clip(initial_codes, actuator_params.code_lo, actuator_params.code_hi)
        self.reg = initial_codes.copy()
        self.pending = initial_codes.copy()
        # every register begins without a pending update.
        self.has_pending = np.zeros((n_worlds, n_rings), np.int8)
        self.last_update = np.full((n_worlds, n_rings), _NEVER, np.int64)
        self.fifo = np.repeat(initial_codes[:, :, None], actuator_params.fifo_depth, axis=2)
        initial_drive_fraction = np.empty((n_worlds, n_rings))
        # derive the settled analog drive from each device’s calibrated initial DAC code.
        for b in range(n_worlds):
            # the initial waveform uses the same nonlinear transfer as later ticks.
            physics_heater_drive_target_row(
                initial_codes[b], actuator_params.bits,
                actuator_params.bit_err_lsb[min(b, actuator_params.bit_err_lsb.shape[0] - 1)],
                actuator_params.inl_bow_lsb[min(b, actuator_params.inl_bow_lsb.shape[0] - 1)],
                initial_drive_fraction[b],
            )
        # initialize both analog states at the settled drive to avoid a spurious startup ramp.
        self.y_slew = initial_drive_fraction.copy()
        self.y_out = initial_drive_fraction.copy()
        self._code_dac = np.zeros((n_worlds, n_rings), np.int64)
        self._u_target = np.zeros((n_worlds, n_rings))
        self._u_avg = np.zeros((n_worlds, n_rings))
        # keep physical output buffers independent of digital register storage.
        self._p_w = np.zeros((n_worlds, n_rings))
        self._v_v = np.zeros((n_worlds, n_rings))
        self._i_a = np.zeros((n_worlds, n_rings))
        self._r_ohm = np.zeros((n_worlds, n_rings))
        self._flags = np.zeros((n_worlds, n_rings), np.int8)
        self._scale = np.ones(n_worlds)
        self._no_cmd = np.zeros((n_worlds, n_rings), np.int64)      # the command arrays of a tick without a command
        self._no_valid = np.zeros((n_worlds, n_rings), np.bool_)


    # DAC register readback (the latched value, never the slewed analog value), (B, N) int64.
    # axes - B = simulated worlds, N = rings or lanes.
    @property
    def io_latched_heater_codes(
        self: HeaterBank,  # self = device (mixed units) - current heater register and analog state - type HeaterBank
    ) -> (
        NDArray[np.int64]  # return = c_reg (codes) - current latched register for each ring - type int64 ndarray, shape (B,N)
    ):
        return self.reg


    # advance one tick.
    # cmd (B, N) int codes with cmd_valid (B, N) bool (default - all valid when cmd is given).
    # t_heater_pre_k (B|1, N|1) K defaults to the TCR reference temperature (no heating).
    # code_add (B|1, N|1) int codes are added to the code leaving the latency FIFO this tick (the dac_glitch fault - None = no glitch).
    # axes - B = simulated worlds, N = rings or lanes.
    def physics_heater_tick(
        self: HeaterBank,  # self = device (mixed units) - current heater register and analog state - type HeaterBank
        tick: int,  # tick = k (ticks) - start of the current plant interval - type int scalar
        cmd: ArrayLike | None = None,  # cmd = c (codes) - requested converter code - type array-like, broadcast to (B,N) or None
        cmd_valid: ArrayLike | None = None,  # cmd_valid = valid (1) - command available on this tick - type array-like, broadcast to (B,N) or None
        t_heater_pre_k: ArrayLike | None = None,  # t_heater_pre_k = T_pre (K) - heater temperature before this interval's own heating - type array-like, broadcast to (B,N) or None
        g_self_k_per_w: ArrayLike = 0.0,  # g_self_k_per_w = g_H (K/W) - in-tick heater temperature rise per watt - type array-like, broadcast to (B,N)
        code_add: ArrayLike | None = None,  # code_add = delta_c (codes) - signed addition at the delayed DAC input - type array-like, broadcast to (B,N) or None
    ) -> (
        HeaterTickOut  # return = outputs (mixed units) - actuator readback and analog output for this tick - type HeaterTickOut
    ):
        params = self.p
        n_worlds, n_rings = params.B, params.N
        # an omitted command holds the previous register value.
        if cmd is None:
            command_codes, command_valid = self._no_cmd, self._no_valid
        else:
            # supplied commands can broadcast over the bank before entering the register path.
            command_codes = np.ascontiguousarray(np.broadcast_to(np.asarray(cmd, dtype=np.int64), (n_worlds, n_rings)))
            # a supplied command applies to every addressed heater unless a validity mask restricts it.
            command_valid = (np.ones((n_worlds, n_rings), np.bool_) if cmd_valid is None
                     else np.ascontiguousarray(np.broadcast_to(np.asarray(cmd_valid, dtype=np.bool_), (n_worlds,
                         n_rings))))
        # default to the heater reference temperature when no prior thermal state is supplied.
        heater_temp_before_own_heat_k = (
            params.tcr_ref_k if t_heater_pre_k is None
            else packing_ring_parameters(t_heater_pre_k, n_worlds, n_rings, "t_heater_pre_k")
        )
        self_heating_gain_k_per_w = packing_ring_parameters(g_self_k_per_w, n_worlds, n_rings, "g_self_k_per_w")
        # model the register, delayed DAC, analog drive, thermal feedback and supply limit in their physical order.
        physics_heater_bank_tick(np.int64(tick), command_codes, command_valid, self.reg, self.pending, self.has_pending,
            self.last_update,
                         self.fifo, self.y_slew, self.y_out, params.law, params.bits, params.bit_err_lsb, params.inl_bow_lsb, params.code_lo, params.code_hi,
                             params.latency_ticks, params.min_update_ticks,
                         params.slew_u_per_s,
                         params.settle_tau_s, params.dt_s, params.r_cold_ohm, params.tcr_per_k, params.tcr_ref_k,
                             params.v_full_scale_v,
                         params.i_full_scale_a, params.p_full_scale_w, params.compliance_v, params.supply_power_max_w,
                         params.supply_current_max_a, heater_temp_before_own_heat_k, self_heating_gain_k_per_w,
                             self._code_dac, self._u_target, self._u_avg,
                         self._p_w, self._v_v, self._i_a, self._r_ohm, self._flags, self._scale,
                         None if code_add is None else np.ascontiguousarray(np.broadcast_to(
                             np.asarray(code_add, dtype=np.int64), (n_worlds, n_rings))))
        # return views of the digital and physical results produced by this same tick.
        return HeaterTickOut(self._p_w, self._v_v, self._i_a, self._r_ohm, self._u_avg, self._code_dac, self.reg,
                             self._flags, self._scale)
