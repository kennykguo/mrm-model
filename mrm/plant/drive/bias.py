# Construct and run a junction-bias converter bank.
from __future__ import annotations

from typing import Any
from numpy.typing import ArrayLike
from numpy.typing import NDArray
from typing import NamedTuple
from mrm.params.realize import PlantParams
from dataclasses import dataclass
import numpy as np
from mrm.plant.drive.bias_step import (
    physics_bias_bank_tick,
)
from mrm.plant.drive.constants import (
    LIGHTMATTER_2026_BIAS_V_MAX, LIGHTMATTER_2026_BIAS_V_MIN, _NEVER,
)
from mrm.plant.drive.packing import (
    helper_update_period_ticks, helper_whole_delay_ticks, packing_dac_bit_errors, packing_ring_parameters,
    packing_world_parameters,
)
from mrm.plant.drive.registers import (
    physics_bias_drive_target_row,
)


# Parameters of the bias DAC path (ring.bias_dac), realized, SI.
# build with `BiasDacParams.build`.
@dataclass
class BiasDacParams:

    dt_s: float                 # plant tick, s
    bits: int                   # DAC code width
    bit_err_lsb: np.ndarray     # (Bx, Nx, bits) bit-weight errors, LSB
    inl_bow_lsb: np.ndarray     # (Bx, Nx) smooth INL bow, LSB
    v_min_v: np.ndarray         # bias at code 0, V (reverse positive)
    v_max_v: np.ndarray         # bias at the full-scale code, V
    latency_ticks: np.ndarray   # (B,) int64 DAC latency, ticks
    fifo_depth: int             # latency FIFO slots
    min_update_ticks: int       # ticks between register writes
    noise_period_ticks: int     # ticks between new DAC noise draws (held in between)
    noise_rms_codes: np.ndarray  # DAC output noise, rms codes
    slew_v_per_s: np.ndarray    # slew limit, V/s (inf = none)
    settle_tau_s: np.ndarray    # settle time constant, s (0 = none)
    B: int = 1
    N: int = 1

    # Full-scale code 2^bits - 1.
    @property
    def helper_maximum_bias_code(
        self: BiasDacParams,  # self = device (mixed units) - current bias converter configuration - type BiasDacParams
    ) -> (
        int  # return = c_FS (codes) - largest representable unsigned code - type int scalar
    ):
        # the all-ones code identifies the upper voltage rail.
        return (1 << self.bits) - 1


    # Bias step per code, V.
    # axes - B = simulated worlds, N = rings or lanes.
    @property
    def physics_bias_voltage_per_code(
        self: BiasDacParams,  # self = device (mixed units) - current bias converter configuration - type BiasDacParams
    ) -> (
        NDArray[np.float64]  # return = delta_V (V/code) - nominal voltage per code - type float64 ndarray, shape (B,N)
    ):
        # divide the voltage span by the number of steps between the two endpoint codes.
        return (self.v_max_v - self.v_min_v) / self.helper_maximum_bias_code


    # return the nearest ideal DAC codes for bias voltage v in V, clipped to the code range.
    # axes - B = simulated worlds, N = rings or lanes.
    def physics_bias_code_for_voltage(
        self: BiasDacParams,  # self = device (mixed units) - current bias converter configuration - type BiasDacParams
        v: ArrayLike,  # v = V (V) - voltage at the device - type array-like, broadcast to (B,N)
    ) -> (
        NDArray[np.int64]  # return = c (codes) - nearest clamped bias code - type int64 ndarray, shape (B,N)
    ):
        # subtract the lower rail before rounding to the nearest ideal voltage code.
        nearest_codes = np.rint((np.asarray(v, dtype=np.float64) - self.v_min_v) / self.physics_bias_voltage_per_code)
        # clip rounded codes to the available unsigned DAC range.
        return np.clip(nearest_codes, 0, self.helper_maximum_bias_code).astype(np.int64)


    # build from SI values.
    # v_min_v/v_max_v default to the printed LIGHTMATTER_2026 axis (1.0 / 3.75 V).
    # bits, rate, latency, slew, settle and noise have no Lightmatter source - tag them assumed in the preset.
    # update_rate_hz sets both the register update interval and the noise redraw period.
    # with update_rate_hz =
    # inf the noise is redrawn every plant tick - its rms (noise_rms_codes) is then dt-invariant, but its spectral density scales with dt.
    # give a finite update rate for a dt-invariant noise spectrum.
    # axes - B = simulated worlds, K = DAC bit weights, N = rings or lanes.
    @classmethod
    def assembly_bias_parameters(
        cls: type[BiasDacParams],  # cls = record (1) - hardware configuration record type - type type[BiasDacParams]
        B: int,  # B = B (1) - number of independent simulated devices - type int scalar
        N: int,  # N = N (1) - rings per device - type int scalar
        dt_s: float,  # dt_s = dt (s) - duration of one plant tick - type float scalar
        *,
        bits: int,  # bits = n_bit (bits) - converter resolution - type int scalar
        v_min_v: ArrayLike = LIGHTMATTER_2026_BIAS_V_MIN,  # v_min_v = V_rail (V) - lower or upper bias-DAC rail - type array-like, broadcast to (B,N)
        v_max_v: ArrayLike = LIGHTMATTER_2026_BIAS_V_MAX,  # v_max_v = V_rail (V) - lower or upper bias-DAC rail - type array-like, broadcast to (B,N)
        update_rate_hz: float = np.inf,  # update_rate_hz = f_update (Hz) - maximum converter update rate - type float scalar
        latency_s: ArrayLike = 0.0,  # latency_s = d (s) - hardware delay or queue allocation horizon - type array-like, broadcast to (B,)
        max_latency_s: ArrayLike | None = None,  # max_latency_s = d (s) - hardware delay or queue allocation horizon - type array-like, broadcast to (B,) or None
        slew_v_per_s: ArrayLike = np.inf,  # slew_v_per_s = dV/dt (V/s) - maximum analog voltage slew - type array-like, broadcast to (B,N)
        settle_tau_s: ArrayLike = 0.0,  # settle_tau_s = tau (s) - first-order analog settling time - type array-like, broadcast to (B,N)
        noise_rms_codes: ArrayLike = 0.0,  # noise_rms_codes = sigma_c (codes) - RMS bias noise amplitude - type array-like, broadcast to (B,N)
        bit_err_lsb: ArrayLike | None = None,  # bit_err_lsb = epsilon_j (LSB) - DAC mismatch by bit with optional device and ring axes - type array-like, broadcast to (B,N,K) or None
        inl_bow_lsb: ArrayLike = 0.0,  # inl_bow_lsb = b_INL (LSB) - midscale endpoint-normalized transfer bow - type array-like, broadcast to (B,N)
    ) -> (
        BiasDacParams  # return = config (mixed units) - resolved converter transfers, hardware bounds and timing - type BiasDacParams
    ):
        # a bias DAC must use a supported positive integer width.
        if not 1 <= int(bits) <= 30:
            raise ValueError("bias DAC bits must be in 1..30")
        lat = packing_world_parameters(helper_whole_delay_ticks(latency_s, dt_s, "ring.bias_dac.latency_s"), B, "latency_s", np.int64)
        # allocate enough delay slots to retain every in-flight bias code.
        depth = int(lat.max()) + 1
        # the caller may reserve storage for a future longer delay.
        if max_latency_s is not None:
            # add one current slot to the largest requested delay.
            depth = max(depth, int(helper_whole_delay_ticks(max_latency_s, dt_s, "max_latency_s").max()) + 1)
        per = helper_update_period_ticks(update_rate_hz, dt_s, "ring.bias_dac.update_rate_hz")
        vmin = packing_ring_parameters(v_min_v, B, N, "v_min_v")
        # preserve separate lower and upper calibrated voltage rails per device and ring.
        vmax = packing_ring_parameters(v_max_v, B, N, "v_max_v")
        slew = packing_ring_parameters(slew_v_per_s, B, N, "slew_v_per_s")
        settle = packing_ring_parameters(settle_tau_s, B, N, "settle_tau_s")
        noise = packing_ring_parameters(noise_rms_codes, B, N, "noise_rms_codes")
        # a valid bias path needs ordered rails and nonnegative settling time and noise.
        if not (np.all(vmax > vmin) and np.all(slew > 0) and np.all(settle >= 0) and np.all(noise >= 0)):
            raise ValueError("need v_max_v > v_min_v, slew_v_per_s > 0, settle_tau_s >= 0, noise_rms_codes >= 0")
        return cls(dt_s=float(dt_s), bits=int(bits), bit_err_lsb=packing_dac_bit_errors(bit_err_lsb, B, N, bits, "bit_err_lsb"),
                   inl_bow_lsb=packing_ring_parameters(inl_bow_lsb, B, N, "inl_bow_lsb"), v_min_v=vmin, v_max_v=vmax,
                   latency_ticks=lat, fifo_depth=depth, min_update_ticks=max(per, 1), noise_period_ticks=max(per, 1),
                   noise_rms_codes=noise, slew_v_per_s=slew, settle_tau_s=settle, B=int(B), N=int(N))


    # build from PlantParams.bias_dac and timing (mrm/params/realization/properties.py).
    # field map - bits, v_min_v, v_max_v, update rate = 1/(update_period_ticks dt) (realize gives 1 tick when ring.bias_dac.update_rate_hz is absent - one update and one noise redraw per tick), latency_s = timing.bias_latency_ticks dt, slew_v_per_s, settle_tau_s, noise_rms_codes.
    # the bias DAC has no INL/DNL keys (ideal transfer).
    # Keyword arguments override any `build` argument.
    # axes - B = simulated worlds.
    @classmethod
    def assembly_bias_from_plant(
        cls: type[BiasDacParams],  # cls = record (1) - hardware configuration record type - type type[BiasDacParams]
        pp: PlantParams,  # pp = device (mixed units) - realized plant parameters - type PlantParams
        *,
        max_latency_s: ArrayLike | None = None,  # max_latency_s = d (s) - hardware delay or queue allocation horizon - type array-like, broadcast to (B,) or None
        **overrides: Any,  # overrides = options (field units) - keyword settings for the selected hardware model - type Any
    ) -> (
        BiasDacParams  # return = config (mixed units) - resolved converter transfers, hardware bounds and timing - type BiasDacParams
    ):
        d, t = pp.bias_dac, pp.timing
        B, N = int(pp.batch), int(pp.n_rings)
        dt = float(t.dt_s)
        per = max(int(d.update_period_ticks), 1)
        # convert the realized bias hardware and timing into builder parameters.
        kw = dict(bits=int(d.bits), v_min_v=np.asarray(d.v_min_v, dtype=float),
                  v_max_v=np.asarray(d.v_max_v, dtype=float), update_rate_hz=1.0 / (per * dt),
                  latency_s=np.asarray(t.bias_latency_ticks, dtype=np.int64).reshape(-1) * dt,
                  max_latency_s=max_latency_s, slew_v_per_s=np.asarray(d.slew_v_per_s, dtype=float),
                  settle_tau_s=np.asarray(d.settle_tau_s, dtype=float),
                  noise_rms_codes=np.asarray(d.noise_rms_codes, dtype=float))
        kw.update(overrides)
        # explicit builder overrides apply after preset-derived settings are assembled.
        return cls.assembly_bias_parameters(B, N, dt, **kw)


# expose one bias tick's outputs as (B, N) views of reusable bank buffers.
# copy arrays that must survive the next step.
class BiasTickOut(NamedTuple):
    v_avg: np.ndarray          # tick-average bias voltage incl. noise and offset, V (reverse positive)
    v_end: np.ndarray          # end-of-tick bias voltage, V
    code_dac: np.ndarray       # code leaving the latency FIFO
    applied_codes: np.ndarray  # register readback (latched value), int64


# State and stepping of the bias DAC path (channel tx.bias) for (B, N) rings.
class BiasBank:

    # initialize bias registers, transport history and filtered voltages at the reset code.
    # axes - B = simulated worlds, N = rings or lanes.
    def __init__(
        self: BiasBank,  # self = device (mixed units) - current bias register and analog state - type BiasBank
        params: BiasDacParams,  # params = config (mixed units) - configured actuator transfer and timing - type BiasDacParams
        initial_code: ArrayLike = 0,  # initial_code = c_init (codes) - initial register code - type array-like, broadcast to (B,N)
    ) -> (
        None  # return = None - initialize the bias registers, queue and analog state - type None
    ):
        actuator_params = self.p = params
        n_worlds, n_rings = actuator_params.B, actuator_params.N
        initial_codes = np.clip(np.broadcast_to(np.asarray(initial_code, dtype=np.int64), (n_worlds,
            n_rings)).copy(), 0, actuator_params.helper_maximum_bias_code)
        self.reg = initial_codes.copy()
        self.pending = initial_codes.copy()
        self.has_pending = np.zeros((n_worlds, n_rings), np.int8)
        # the first register write must pass the minimum-update timing test.
        self.last_update = np.full((n_worlds, n_rings), _NEVER, np.int64)
        self.fifo = np.repeat(initial_codes[:, :, None], actuator_params.fifo_depth, axis=2)
        initial_bias_v = np.empty((n_worlds, n_rings))
        # apply each device’s actual DAC calibration to its initial bias code.
        for b in range(n_worlds):
            # the initial analog state equals the voltage implied by the reset register.
            physics_bias_drive_target_row(initial_codes[b], actuator_params.bits, actuator_params.bit_err_lsb[min(b,
                actuator_params.bit_err_lsb.shape[0] - 1)],
                            actuator_params.inl_bow_lsb[min(b, actuator_params.inl_bow_lsb.shape[0] - 1)],
                            actuator_params.v_min_v[min(b, actuator_params.v_min_v.shape[0] - 1)],
                                actuator_params.v_max_v[min(b, actuator_params.v_max_v.shape[0] - 1)],
                            initial_bias_v[b])
        self.y_slew = initial_bias_v.copy()
        self.y_out = initial_bias_v.copy()
        # start with zero held bias noise until the first noise sample.
        self.noise_hold = np.zeros((n_worlds, n_rings))
        self._code_dac = np.zeros((n_worlds, n_rings), np.int64)
        self._v_target = np.zeros((n_worlds, n_rings))
        self._v_avg = np.zeros((n_worlds, n_rings))
        self._v_end = np.zeros((n_worlds, n_rings))
        self._no_offset = np.zeros((1, 1))        # v_offset of a tick without a scenario bias offset
        self._no_noise = np.zeros((n_worlds, n_rings))         # z of a tick without noise draws
        self._no_cmd = np.zeros((n_worlds, n_rings), np.int64)
        self._no_valid = np.zeros((n_worlds, n_rings), np.bool_)


    # DAC register readback (the latched value), (B, N) int64.
    # axes - B = simulated worlds, N = rings or lanes.
    @property
    def io_latched_bias_codes(
        self: BiasBank,  # self = device (mixed units) - current bias register and analog state - type BiasBank
    ) -> (
        NDArray[np.int64]  # return = c_reg (codes) - current latched register for each ring - type int64 ndarray, shape (B,N)
    ):
        return self.reg


    # advance one bias tick and return views of the updated outputs.
    # z holds (B, N) standard-normal draws from the counter RNG.
    # v_offset is an additive scenario offset in V and broadcasts to (B, N).
    # no command holds the register.
    # no z supplies zero noise draws.
    # axes - B = simulated worlds, N = rings or lanes.
    def physics_bias_tick(
        self: BiasBank,  # self = device (mixed units) - current bias register and analog state - type BiasBank
        tick: int,  # tick = k (ticks) - start of the current plant interval - type int scalar
        cmd: ArrayLike | None = None,  # cmd = c (codes) - requested converter code - type array-like, broadcast to (B,N) or None
        cmd_valid: ArrayLike | None = None,  # cmd_valid = valid (1) - command available on this tick - type array-like, broadcast to (B,N) or None
        z: ArrayLike | None = None,  # z = z (1) - standard normal noise draw - type array-like, broadcast to (B,N) or None
        v_offset: ArrayLike | None = None,  # v_offset = delta_V (V) - external bias voltage offset - type array-like, broadcast to (B,N) or None
    ) -> (
        BiasTickOut  # return = outputs (mixed units) - actuator readback and analog output for this tick - type BiasTickOut
    ):
        params = self.p
        n_worlds, n_rings = params.B, params.N
        # an omitted bias command leaves each channel’s register untouched.
        if cmd is None:
            command_codes, command_valid = self._no_cmd, self._no_valid
        else:
            # broadcast supplied codes to physical device and ring positions.
            command_codes = np.ascontiguousarray(np.broadcast_to(np.asarray(cmd, dtype=np.int64), (n_worlds, n_rings)))
            # supplying a command implies a write unless a validity mask suppresses it.
            command_valid = (np.ones((n_worlds, n_rings), np.bool_) if cmd_valid is None
                     else np.ascontiguousarray(np.broadcast_to(np.asarray(cmd_valid, dtype=np.bool_), (n_worlds,
                         n_rings))))
        # an absent noise draw contributes zero bias perturbation.
        noise_draws = self._no_noise if z is None else np.ascontiguousarray(np.broadcast_to(np.asarray(z,
            np.float64), (n_worlds, n_rings)))
        # an absent external voltage disturbance preserves the calibrated bias.
        bias_offset_v = self._no_offset if v_offset is None else packing_ring_parameters(v_offset, n_worlds, n_rings, "v_offset")
        physics_bias_bank_tick(np.int64(tick), command_codes, command_valid, self.reg, self.pending, self.has_pending,
            self.last_update,
                       self.fifo, self.y_slew, self.y_out, self.noise_hold, params.bits, params.bit_err_lsb,
                           params.inl_bow_lsb,
                       params.v_min_v, params.v_max_v, params.latency_ticks, params.min_update_ticks,
                           params.noise_period_ticks,
                       params.noise_rms_codes, noise_draws, params.slew_v_per_s, params.settle_tau_s, params.dt_s,
                           bias_offset_v,
                       self._code_dac, self._v_target, self._v_avg, self._v_end)
        # provide both mean interval voltage and the endpoint for different downstream models.
        return BiasTickOut(self._v_avg, self._v_end, self._code_dac, self.reg)
