# Construct the laser hardware and advance its cached noise state.
from __future__ import annotations

from numpy.typing import ArrayLike
from numpy.typing import NDArray
from mrm.params.realize import PlantParams
from dataclasses import dataclass
import math
import numpy as np
from mrm.core import rng
from mrm.plant.light_source.constants import (
    DRIFT_GRID_S_DEFAULT, LEVY_DEPTH,
)
from mrm.plant.light_source.emission import (
    physics_emit_laser_lines, physics_emit_laser_lines_parallel,
)
from mrm.plant.light_source.grid import (
    LineTable,
)
from mrm.plant.light_source.variation import (
    assembly_world_stream_keys, helper_broadcast_line_values, helper_broadcast_world_values,
)


# Realized laser lines for B worlds and L lines, SI.
# build with `build` or `from_plant_params`.
@dataclass
class LaserHw:

    B: int
    L: int
    dt_s: float                  # plant tick, s
    lines: LineTable
    f0_hz: np.ndarray            # (B, L) grid + static error, Hz
    p0_w: np.ndarray             # (B, L) power at the module output, W
    f_rate_hz_per_s: np.ndarray  # (B, L) linear frequency drift, Hz/s
    p_rate_per_s: np.ndarray     # (B, L) linear relative power drift, 1/s
    f_rw_hz_per_rt_s: np.ndarray  # (B, L) frequency random walk, Hz/sqrt(s)
    p_rw_per_rt_s: np.ndarray    # (B, L) relative power random walk, 1/sqrt(s)
    rho_f: np.ndarray            # (B,) variance fraction of the frequency walk shared by a module's lines
    rho_p: np.ndarray            # (B,) the same for the power walk
    rin_per_hz: np.ndarray       # (B,) one-sided RIN, 1/Hz
    grid_s: float = DRIFT_GRID_S_DEFAULT   # Brownian grid period, scenario s
    depth: int = LEVY_DEPTH                # Levy construction depth (2^depth grid steps)
    tune_lsb_hz: float = 0.0               # frequency step per laser.tune code, Hz

    # build the laser lines of B worlds from their settings (plant tick dt_s, s - line table `lines`).
    # power_w, static_error_hz and the drift coefficients broadcast to (B, L) (1-D of length L - per line - of length B - per world).
    # rho_f, rho_p (the shared variance fraction per module - 0 = independent lines, 1 = the module drifts as one) and rin_per_hz (one-sided, 1/Hz - 10^(dB/10)) are per world.
    # axes - B = simulated worlds, L = laser lines.
    @classmethod
    def assembly_laser_hardware(
        cls: type[LaserHw],  # cls = LaserHw (mixed units) - realized optical source settings - type type[LaserHw]
        B: int,  # B = B (1) - number of simulated devices - type int scalar
        dt_s: float,  # dt_s = h (s) - plant tick duration - type float scalar
        lines: LineTable,  # lines = grid (mixed units) - ordered optical frequencies and source module indices - type LineTable
        *,
        power_w: ArrayLike,  # power_w = P_0 (W) - nominal optical power before scenario disturbances - type array-like, broadcast to (B,L)
        static_error_hz: ArrayLike = 0.0,  # static_error_hz = Delta_f_static (Hz) - time-independent device frequency error - type array-like, broadcast to (B,L)
        f_rate_hz_per_s: ArrayLike = 0.0,  # f_rate_hz_per_s = df/dt (Hz/s) - deterministic frequency drift rate - type array-like, broadcast to (B,L)
        p_rate_per_s: ArrayLike = 0.0,  # p_rate_per_s = dP_rel/dt (1/s) - deterministic fractional power drift rate - type array-like, broadcast to (B,L)
        f_rw_hz_per_rt_s: ArrayLike = 0.0,  # f_rw_hz_per_rt_s = sigma_f (Hz/sqrt(s)) - frequency random walk amplitude - type array-like, broadcast to (B,L)
        p_rw_per_rt_s: ArrayLike = 0.0,  # p_rw_per_rt_s = sigma_P (1/sqrt(s)) - relative power random walk amplitude - type array-like, broadcast to (B,L)
        rho_f: ArrayLike = 0.0,  # rho_f = rho (1) - fraction of random walk variance common to the module - type array-like, broadcast to (B,)
        rho_p: ArrayLike = 0.0,  # rho_p = rho (1) - fraction of random walk variance common to the module - type array-like, broadcast to (B,)
        rin_per_hz: ArrayLike = 0.0,  # rin_per_hz = RIN (1/Hz) - one-sided relative intensity noise density - type array-like, broadcast to (B,)
        grid_s: float = DRIFT_GRID_S_DEFAULT,  # grid_s = h_g (s) - duration of a slow-drift grid interval - type float scalar
        depth: int = LEVY_DEPTH,  # depth = d (1) - number of dyadic levels in the Brownian construction - type int scalar
        tune_lsb_hz: float = 0.0,  # tune_lsb_hz = g_tune (Hz/code) - frequency step produced by one tuning code - type float scalar
    ) -> (
        LaserHw  # return = hardware (mixed units) - realized line grid and laser drift parameters - type LaserHw
    ):
        L = lines.helper_line_count
        rf = helper_broadcast_world_values(rho_f, B, "rho_f")
        rp = helper_broadcast_world_values(rho_p, B, "rho_p")
        # shared variance fractions must leave a nonnegative independent component.
        if np.any((rf < 0) | (rf > 1)) or np.any((rp < 0) | (rp > 1)):
            raise ValueError("rho_f and rho_p must be in [0, 1]")
        rin = helper_broadcast_world_values(rin_per_hz, B, "rin_per_hz")
        # noise spectral density cannot produce a negative variance.
        if np.any(rin < 0):
            raise ValueError("rin_per_hz must be >= 0 (linear 1/Hz)")
        # a positive grid period and bounded tree depth keep Brownian node indices representable.
        if not (grid_s > 0 and 1 <= int(depth) <= 60):
            raise ValueError("need grid_s > 0 and 1 <= depth <= 60")
        p0 = helper_broadcast_line_values(power_w, B, L, "power_w")
        # nominal source power must be nonnegative for every line.
        if np.any(p0 < 0):
            raise ValueError("power_w must be >= 0")
        # combine the common grid with static device errors before time-dependent drift.
        return cls(B=int(B), L=L, dt_s=float(dt_s), lines=lines,
                   f0_hz=lines.freq_hz[None, :] + helper_broadcast_line_values(static_error_hz, B, L, "static_error_hz"), p0_w=p0,
                   f_rate_hz_per_s=helper_broadcast_line_values(f_rate_hz_per_s, B, L, "f_rate_hz_per_s"),
                   p_rate_per_s=helper_broadcast_line_values(p_rate_per_s, B, L, "p_rate_per_s"),
                   f_rw_hz_per_rt_s=helper_broadcast_line_values(f_rw_hz_per_rt_s, B, L, "f_rw_hz_per_rt_s"),
                   p_rw_per_rt_s=helper_broadcast_line_values(p_rw_per_rt_s, B, L, "p_rw_per_rt_s"), rho_f=rf, rho_p=rp, rin_per_hz=rin,
                   grid_s=float(grid_s), depth=int(depth), tune_lsb_hz=float(tune_lsb_hz))


    # build laser settings from realized line frequencies, power, RIN, and optional tuning scale.
    # realize already includes static line offsets.
    # compute their difference from the nominal grid rather than drawing another static error.
    # drift settings remain keyword overrides because they have no schema keys.
    # lines defaults to LineTable.assembly_lines_from_preset.
    @classmethod
    def assembly_laser_from_preset(
        cls: type[LaserHw],  # cls = LaserHw (mixed units) - realized optical source settings - type type[LaserHw]
        pp: PlantParams,  # pp = params (mixed units) - realized laser parameters and channel plan - type PlantParams
        lines: LineTable | None = None,  # lines = grid (mixed units) - ordered optical frequencies and source module indices - type LineTable or None
        **kw: object,  # kw = override (field units) - named hardware settings overriding the preset - type object
    ) -> (
        LaserHw  # return = hardware (mixed units) - realized line grid and laser drift parameters - type LaserHw
    ):
        laser_params = pp.laser
        # use a supplied line plan when the caller selects a subset of the realized optical grid.
        lines = LineTable.assembly_lines_from_preset(pp) if lines is None else lines
        B = int(pp.batch)
        realized_frequencies_hz = np.asarray(laser_params.line_freq_hz, dtype=float)
        # subtract the unperturbed grid to isolate fabrication offset from later drift.
        static_offsets_hz = realized_frequencies_hz - lines.freq_hz[None, :]
        # older realized parameter records can omit the optional laser-tuning calibration.
        tune_lsb_hz = pp.values.get("laser.tune.lsb_hz") if hasattr(pp, "values") else None
        # carry the realized per-line drift and nominal powers into the hardware constructor.
        settings = dict(power_w=np.asarray(laser_params.power_w, dtype=float), static_error_hz=static_offsets_hz,
                    rin_per_hz=np.asarray(laser_params.rin_per_hz, dtype=float).reshape(-1),
                    tune_lsb_hz=float(np.asarray(tune_lsb_hz).reshape(-1)[0]) if tune_lsb_hz is not None else 0.0)
        settings.update(kw)
        return cls.assembly_laser_hardware(B, float(pp.timing.dt_s), lines, **settings)


# Per-tick line frequencies and powers for B worlds (the Python state over physics_emit_laser_lines).
# Usage - -
# hw = LaserHw.assembly_laser_hardware(B, 1e-6, assembly_interleaved_lightmatter_2026_grid().helper_select_direction('tx'), power_w=10e-3, rin_per_hz=10**(-14.5))
# bank = LaserBank(hw, scenario_seeds=rng.assembly_world_seeds(3, B), time_compression=1.0)
# f_hz, p_w = bank.physics_emit_tick(k, enable=..., f_offset_hz=..., p_scale=..., tune_codes=...)
class LaserBank:

    # allocate reusable laser outputs and independent random-walk state for each simulated device.
    # axes - B = simulated worlds.
    def __init__(
        self: LaserBank,  # self = LaserBank (mixed units) - cached drift endpoints and line output buffers - type LaserBank
        hw: LaserHw,  # hw = hardware (mixed units) - realized line grid and laser drift parameters - type LaserHw
        scenario_seeds: ArrayLike,  # scenario_seeds = seed (1) - random seed for each simulated device - type array-like, broadcast to (B,)
        noise_seeds: ArrayLike | None = None,  # noise_seeds = seed (1) - random seed for each simulated device - type array-like, broadcast to (B,) or None
        time_compression: float = 1.0,  # time_compression = c_t (1) - scenario time advanced per unit simulation time - type float scalar
    ) -> (
        None  # return = None - initialize caches and reusable line outputs - type None
    ):
        self.hw = hw
        B, L = hw.B, hw.L
        # time compression scales drift forward at the physical rate or faster.
        if not (time_compression >= 1.0 and math.isfinite(time_compression)):
            raise ValueError("time_compression must be finite and >= 1")
        self.tcomp = float(time_compression)
        M = hw.lines.helper_source_module_count
        self.cache_j = np.full((B, 1), -1, np.int64)
        # each cached endpoint stores both walks for every line and module.
        self.w_lo = np.zeros((B, 2, L + M))
        self.w_hi = np.zeros((B, 2, L + M))
        self.f = np.zeros((B, L))
        self.p = np.zeros((B, L))
        self._en = np.ones((B, L), np.bool_)
        self._zero = np.zeros((B, L))
        # reusable identity factors leave frequency and power unchanged in an undisturbed scenario.
        self._one = np.ones((B, L))
        self.cache_reset_laser_noise_paths(scenario_seeds, noise_seeds)


    # reset drift and RIN keys and invalidate cached Brownian nodes.
    # scenario_seeds keys drift.
    # noise_seeds keys RIN and defaults to scenario_seeds when supplied.
    # fixed line frequencies and other realized device properties stay unchanged.
    # axes - B = simulated worlds.
    def cache_reset_laser_noise_paths(
        self: LaserBank,  # self = LaserBank (mixed units) - cached drift endpoints and line output buffers - type LaserBank
        scenario_seeds: ArrayLike | None = None,  # scenario_seeds = seed (1) - random seed for each simulated device - type array-like, broadcast to (B,) or None
        noise_seeds: ArrayLike | None = None,  # noise_seeds = seed (1) - random seed for each simulated device - type array-like, broadcast to (B,) or None
    ) -> (
        None  # return = None - invalidate saved drift intervals and apply the requested noise seeds - type None
    ):
        B = self.hw.B
        # changing the scenario seed selects a new slow drift history.
        if scenario_seeds is not None:
            self.key_drift = assembly_world_stream_keys(scenario_seeds, B, rng.Stream.LASER_DRIFT)
            # with only one seed supplied the two noise sources still use distinct stream identifiers.
            if noise_seeds is None:
                noise_seeds = scenario_seeds
        # rekey intensity fluctuations independently when the caller supplies a noise seed.
        if noise_seeds is not None:
            self.key_rin = assembly_world_stream_keys(noise_seeds, B, rng.Stream.LASER_RIN)
        self.cache_j[:] = -1


    # return line frequencies in Hz and powers in W for interval [k, k+1).
    # both arrays have shape (B, L) and reuse internal buffers.
    # copy them to retain the result.
    # enable is clipped to [0, 1] and scales power.
    # f_offset_hz adds a scenario frequency shift.
    # p_scale is a linear power multiplier — convert laser.power_delta_db with 10**(dB/10).
    # tune_codes adds tune_codes*hw.tune_lsb_hz.
    # time compression acts on slow drift, not on RIN.
    # axes - B = simulated worlds, L = laser lines.
    def physics_emit_tick(
        self: LaserBank,  # self = LaserBank (mixed units) - cached drift endpoints and line output buffers - type LaserBank
        k: int,  # k = k (ticks) - plant interval index - type int scalar
        enable: ArrayLike | None = None,  # enable = e (1) - gate for each emitted line - type array-like, broadcast to (B,L) or None
        f_offset_hz: ArrayLike | None = None,  # f_offset_hz = Delta_f (Hz) - scenario frequency step - type array-like, broadcast to (B,L) or None
        p_scale: ArrayLike | None = None,  # p_scale = s_P (1) - scenario power multiplier - type array-like, broadcast to (B,L) or None
        tune_codes: ArrayLike | None = None,  # tune_codes = c_tune (codes) - laser tuning register per line - type array-like, broadcast to (B,L) or None
        parallel: bool = False,  # parallel = parallel (1) - whether device updates use the parallel kernel - type bool scalar
    ) -> tuple[
        NDArray[np.float64],  # return[0] = f (Hz) - emitted optical frequency written per line - type float64 ndarray, shape (B,L)
        NDArray[np.float64],  # return[1] = P (W) - emitted optical power written per line - type float64 ndarray, shape (B,L)
    ]:
        hw = self.hw
        B, L = hw.B, hw.L
        # an omitted scenario offset leaves the carrier frequency at the drifted grid value.
        frequency_offset_hz = self._zero if f_offset_hz is None else helper_broadcast_line_values(f_offset_hz, B, L, "f_offset_hz")
        # unit gain preserves the drifted optical power in the absence of a power step.
        power_scale = self._one if p_scale is None else helper_broadcast_line_values(p_scale, B, L, "p_scale")
        # without a gate all lines use the preallocated enabled mask.
        if enable is None:
            enabled_lines = self._en
        else:
            enable_fraction = np.clip(helper_broadcast_line_values(enable, B, L, "enable"), 0.0,
                1.0)   # bool -> 0/1 - a fraction scales the power
            enabled_lines = enable_fraction > 0.0
            # fractional enables represent a power ramp before the line reaches full output.
            if np.any((enable_fraction > 0.0) & (enable_fraction < 1.0)):
                # scale the optical power once for a partially enabled line.
                power_scale = power_scale * enable_fraction
        # convert the tuning register to hertz using the calibrated frequency step per code.
        tuning_offset_hz = self._zero if tune_codes is None else helper_broadcast_line_values(tune_codes, B, L,
            "tune_codes") * hw.tune_lsb_hz
        # select the execution path by device parallelism while preserving the same per-world noise draws.
        tick_kernel = physics_emit_laser_lines_parallel if parallel else physics_emit_laser_lines
        tick_kernel(np.int64(k), hw.dt_s, self.tcomp, hw.grid_s, hw.depth, hw.f0_hz, hw.p0_w, hw.f_rate_hz_per_s,
           hw.p_rate_per_s, hw.f_rw_hz_per_rt_s, hw.p_rw_per_rt_s, hw.rho_f, hw.rho_p, hw.lines.source_laser,
           hw.lines.helper_source_module_count, hw.rin_per_hz, enabled_lines, frequency_offset_hz, power_scale, tuning_offset_hz,
               self.key_drift, self.key_rin, self.cache_j, self.w_lo,
           self.w_hi, self.f, self.p)
        return (
            self.f,
            self.p,
        )
