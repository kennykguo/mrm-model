# measure a drop-monitor peak, then hold a chosen fraction with heater PI feedback.
# y_set=fraction*measured_peak.
# fraction is a controller hyperparameter, default 0.7 or 70%.
# set controller.params.fraction to change it.
# this is a monitor reading, not through-transmission
# T=0.7, a universal maximum-slope point, or a guaranteed modulation optimum.
# each ring starts on its assigned line's hot stable branch, supplied by acquisition or a warm start.
# MAP lowers heater code, measures peak and local slope, then LOCK adjusts heater code toward y_set.
# CAPTURE handles a cold start.
# RETURN/RECAPTURE ramp back after a fold crossing.
# DECLIP handles an ADC-clipped peak.
# invalid, missing, or inactive-ring samples hold state and output.
# start='lock' skips mapping and uses supplied peak_codes/slope_per_code.
# start='capture' acquires first.
# see _helper_pi_ring_step for the state transitions and _helper_pi_error for the feedback sign.
# PiLock is the Python reference.
# PiLockCompiled uses packing_pi_lock_initial_arrays/helper_pi_lock_compiled_step with the same arithmetic order.
# helpers provide token-filtered NominalModel, monitor block means, and driver-law gain scheduling.
# dither, feedforward, and midranging controllers reuse them.
# units are heater/monitor codes and s.
# pm is used in telemetry only.
# design sources are thermal/control notes C1/C3 and Kramnik et al. 2024's hot-to-cold sweep and PI.
# acquisition follows PAT-3, US12470304B2.
# see archive/docs/handoff/controllers_a.md for the controller group.
from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np

from mrm.control.api import (
    BaseController,
    CompiledController,
    ControllerSpec,
    Observation,
)
from mrm.control.baselines.proportional_integral.compiled import (
    _APPLIED,
    _COUNT,
    _FP_CODE_HI,
    _FP_CODE_LO,
    _FP_FALL_FRAC,
    _FP_FALL_LEVEL,
    _FP_REC_DROP,
    _FP_REC_LEVEL,
    _FP_RECAP_STEP,
    _FP_SPAN,
    _FS_HIST,
    _FS_PEAK,
    _FS_SLOPE,
    _FS_U,
    _FS_U_GUARD,
    _FS_Y,
    _HEATER,
    _IP_H,
    _IP_HAS_INIT,
    _IP_INIT_CODES,
    _IP_J,
    _IP_M,
    _IP_N_RINGS,
    _IP_OFF_APPLIED,
    _IP_OFF_COUNT,
    _IP_OFF_HEATER,
    _IP_OFF_SAMPLES,
    _IP_OFF_VALID,
    _IS_HIST_N,
    _IS_LOCK_CNT,
    _IS_N_FALL,
    _IS_PER_RING,
    _IS_STATE,
    _N_USER_F,
    _N_USER_I,
    _OVER,
    _SAMPLES,
    _VALID,
    packing_pi_lock_initial_arrays,
    helper_pi_lock_compiled_step,
)
from mrm.control.baselines.proportional_integral.design import (
    _START,
    KNOWLEDGE_KEYS,
    LAW_LINEAR,
    LAW_NONE,
    LAW_QUADRATIC,
    ST_CAPTURE,
    ST_DECLIP,
    ST_FAULT,
    ST_HOLD,
    ST_LOCK,
    ST_MAP,
    ST_RECAPTURE,
    ST_RETURN,
    STATE_NAMES,
    NominalModel,
    helper_block_inputs,
    assembly_pi_gains,
    helper_schedule_law_code,
    assembly_controller_params,
    helper_monitor_block_mean,
    helper_broadcast_per_ring,
    helper_gain_schedule,
)
from mrm.control.baselines.proportional_integral.tracking import (
    _helper_pi_error,
    _helper_pi_ring_step,
    _PiRing,
)
from mrm.control.registry import assembly_register_controller

__all__ = [
    'KNOWLEDGE_KEYS',
    'LAW_LINEAR',
    'LAW_NONE',
    'LAW_QUADRATIC',
    'NominalModel',
    'PiLock',
    'PiLockCompiled',
    'STATE_NAMES',
    'ST_CAPTURE',
    'ST_DECLIP',
    'ST_FAULT',
    'ST_HOLD',
    'ST_LOCK',
    'ST_MAP',
    'ST_RECAPTURE',
    'ST_RETURN',
    '_APPLIED',
    '_COUNT',
    '_FP_CODE_HI',
    '_FP_CODE_LO',
    '_FP_FALL_FRAC',
    '_FP_FALL_LEVEL',
    '_FP_RECAP_STEP',
    '_FP_REC_DROP',
    '_FP_REC_LEVEL',
    '_FP_SPAN',
    '_FS_HIST',
    '_FS_PEAK',
    '_FS_SLOPE',
    '_FS_U',
    '_FS_U_GUARD',
    '_FS_Y',
    '_HEATER',
    '_IP_H',
    '_IP_HAS_INIT',
    '_IP_INIT_CODES',
    '_IP_J',
    '_IP_M',
    '_IP_N_RINGS',
    '_IP_OFF_APPLIED',
    '_IP_OFF_COUNT',
    '_IP_OFF_HEATER',
    '_IP_OFF_SAMPLES',
    '_IP_OFF_VALID',
    '_IS_HIST_N',
    '_IS_LOCK_CNT',
    '_IS_N_FALL',
    '_IS_PER_RING',
    '_IS_STATE',
    '_N_USER_F',
    '_N_USER_I',
    '_OVER',
    '_PiRing',
    '_SAMPLES',
    '_START',
    '_VALID',
    '_helper_pi_error',
    '_helper_pi_ring_step',
    'helper_block_inputs',
    'assembly_pi_gains',
    'helper_schedule_law_code',
    'assembly_controller_params',
    'helper_monitor_block_mean',
    'helper_broadcast_per_ring',
    'packing_pi_lock_initial_arrays',
    'helper_pi_lock_compiled_step',
    'helper_gain_schedule',
]


# refuse PiLock settings outside their supported values before any state is built.
def _validation_pi_params(
    p: PiLock.Params,  # p = params (mixed units) - PiLock settings to check - type PiLock.Params
    name: str,  # name = name (1) - controller name that prefixes each error message - type str
) -> None:  # return = None - raises ValueError for the first unsupported setting - type None
    # refuse an unknown start mode.
    if p.start not in _START:
        raise ValueError(f"{name}: start must be one of {sorted(_START)}, got {p.start!r}")
    # refuse a target fraction outside the supported [0.05, 0.98] range.
    if not 0.05 <= p.fraction <= 0.98:
        raise ValueError(f"{name}: fraction {p.fraction} outside [0.05, 0.98]")
    # refuse a fall history, MAP buffer or slope-fit half-width below its minimum size.
    if p.jump_steps < 1 or p.map_buffer < 8 or p.fit_half_width < 1:
        raise ValueError(f"{name}: jump_steps >= 1, fit_half_width >= 1 and map_buffer >= 8 required")
    # refuse an unknown gain-schedule law.
    if p.schedule not in ("auto", "quadratic", "linear", "none"):
        raise ValueError(f"{name}: schedule must be auto | quadratic | linear | none, got {p.schedule!r}")
    # every sweep must move the heater, so each step must be positive.
    if min(p.map_step_codes, p.fine_step_codes, p.ramp_step_codes, p.recapture_step_codes) <= 0:
        raise ValueError(f"{name}: sweep steps must be > 0 codes")


# run the Python fraction-of-measured-peak PI heater lock.
# the stored peak is not remeasured during LOCK.
# laser power, dark current, and neighbour-line light
# can therefore move the detuning associated with y_set.
# with default hyperparameter f=0.7, a -1 dB
# laser step moves nominal delta from about 0.65*w to 0.36*w.
# clipping underestimates the true peak.
# a fold crossing requires recapture.
# tests/verification/test_ctrl_a_pi.py covers these effects.
# telemetry uses (B, N) arrays for state, locked, peak, slope, error, fall count, and heater output.
# detuning_est_pm uses a Lorentzian inversion when linewidth knowledge is granted, otherwise NaN.
# integrator telemetry is heater code u.
# integrator_saturated marks a clamped LOCK output.
@assembly_register_controller("pi_lock")
class PiLock(BaseController):
    name = "pi_lock"

    # configure target, sweep/recovery rules, PI gains, and telemetry thresholds.
    # fraction=0.7 is a tunable hyperparameter — 70% of the measured monitor peak, not transmission.
    # step sizes, detection ratios, guards, crossover, and lock thresholds are controller design choices.
    # init_codes/peak_codes/slope_per_code accept measured handoff or factory data.
    # latency_ticks declares the controller pipeline delay.
    # preserve hardware code limits from ControllerSpec.
    @dataclass
    class Params:
        fraction: float = 0.7              # tunable hyperparameter - 70% of the measured peak, red (stable) side
        start: str = "map"                 # map | lock (factory table) | capture (ramp up to a capture, then map)
        init_codes: object = None          # hand-off heater code(s) - scalar, (N,) or (B, N) - None = tx.heater.applied
        peak_codes: object = None          # factory peak monitor code(s) (start='lock')
        slope_per_code: object = None      # factory dy/dcode at the set-point, codes/code < 0 (start='lock')
        crossover_hz: float = 2500.0       # Hz - design choice for loop delays of ~12 us and the 13 us slow pole
        ti_s: float | None = None          # PI zero (s) - None = nominal tau_slow (thermal_dynamics token) or 13 us
        k2: float = 0.0                    # type-2 gain per step (0 = type 1) - its velocity v is reset at a clamp
        schedule: str = "auto"             # driver-law gain schedule - auto | quadratic | linear | none
        sigma_min: float = 0.5             # clip of the gain schedule sigma(u)
        sigma_max: float = 4.0
        map_step_codes: float = 8.0        # MAP down-step on the flank of the stable branch
        fine_step_codes: float = 1.0       # smallest MAP step near the top (the fold is ~9 pm past the peak in lightmatter_2026_eight_ring_transmitter)
        near_ratio: float = 0.5            # MAP slope below near_ratio * the flank slope - near the top (fine, armed)
        map_settle_steps: int = 6          # MAP steps before slopes are used (the first responses lag the steps)
        slope_window: int = 3              # MAP slope over the last slope_window steps
        ref_steps: int = 8                 # MAP steps averaged into the flank slope reference
        peak_drop_frac: float = 2e-4       # peak passed - y < (1 - peak_drop_frac) * max (~2.4 pm past a 170 pm HWHM)
        ramp_step_codes: float = 16.0      # RETURN / CAPTURE / DECLIP up-ramp, codes
        recapture_step_codes: float = 32.0
        recapture_span_codes: float = 8000.0  # RETURN/RECAPTURE gives up this far above the guard (-> FAULT)
        fall_frac: float = 0.35            # fall-off - drop > fall_frac * peak within jump_steps steps ...
        fall_level: float = 0.4            # ... to below fall_level * peak (a PI transient from the peak stays above)
        recapture_level: float = 0.3       # RETURN/RECAPTURE ends once the monitor peaked above level * peak ...
        recapture_drop: float = 0.02       # ... and fell back by this fraction (the ring is then red of the peak)
        guard_frac: float = 0.5            # accept a capture only above u_peak (u_fall in LOCK) + guard_frac * (MAP start - peak code) - rejects captures by another line or order (lightmatter_2026_eight_ring_transmitter - the next order of rings 4-7 is 3.4 FWHM from line n-4, BND-1, the adjacent-order check)
        guard_codes: float = 500.0         # the guard when no MAP was run (start='lock')
        capture_ratio: float = 2.0         # start='capture' - a resonance was seen once max(y) > ratio * min(y) +
        # capture_min_codes (since the start) - then wait for the fall back
        capture_min_codes: float = 500.0
        jump_steps: int = 3                # J - length of the fall-off (jump-detection) history, steps
        lock_tol: float = 0.02             # |y/M_pk - f| < lock_tol for lock_steps steps -> telemetry 'locked'
        lock_steps: int = 20
        fit_half_width: int = 4            # points on each side of the f-crossing in the slope fit
        map_buffer: int = 4096             # longest MAP, steps
        start_delay_s: float = 0.0         # hold the hand-off code this long before starting (thermal settling)
        latency_ticks: int = 0             # digital pipeline depth, ticks (the command latches this late)

    # resolve and check the settings, then expose the declared pipeline latency before reset.
    def __init__(
        self: PiLock,  # self = controller (mixed units) - heater feedback state and target fraction of the monitor peak - type PiLock
        params: Mapping[str, Any] | PiLock.Params | None = None,  # params = params (mixed units) - setting values or a Params instance, or None for defaults - type mapping, PiLock.Params or None
        **overrides: Any,  # overrides = overrides (mixed units) - individual Params fields that replace those in params - type dict of keyword values
    ) -> None:  # return = None - stores the checked settings and latency_ticks on self - type None
        super().__init__(params, **overrides)
        _validation_pi_params(self.params, self.name)
        self.latency_ticks = int(self.params.latency_ticks)

    # the per-step settings tuple of `_helper_pi_ring_step` (same order as its unpacking).
    def _packing_ring_step_settings(
        self: PiLock,  # self = controller (mixed units) - heater feedback state and target fraction of the monitor peak - type PiLock
        spec: ControllerSpec,  # spec = spec (mixed units) - controller channel layout, sensor names and allowed actuator ranges - type ControllerSpec
    ) -> tuple:  # return = cfg (mixed units) - 32 per-step settings in the order _helper_pi_ring_step unpacks them - type tuple of float and int
        p = self.params
        self.nominal = NominalModel.assembly_from_spec(spec)
        self.law = helper_schedule_law_code(p.schedule, self.nominal)
        self.k_c, self.t_ratio = assembly_pi_gains(spec, self.nominal, p.crossover_hz, p.ti_s)
        self.code_lo, self.code_hi = float(spec.heater_dac.code_min), float(spec.heater_dac.code_max)
        return (
            float(p.fraction),
            self.k_c,
            self.t_ratio,
            float(p.k2),
            float(p.sigma_min),
            float(p.sigma_max),
            float(p.map_step_codes),
            float(p.ramp_step_codes),
            float(p.recapture_step_codes),
            float(p.fall_frac),
            0.0,                          # spare slot (_FP_RESERVED of the compiled layout)
            float(p.capture_ratio),
            float(p.capture_min_codes),
            float(p.lock_tol),
            float(p.fine_step_codes),
            float(p.near_ratio),
            float(p.peak_drop_frac),
            float(p.guard_frac),
            float(p.guard_codes),
            float(p.fall_level),
            float(p.recapture_level),
            float(p.recapture_drop),
            int(self.law),
            int(p.fit_half_width),
            int(p.map_settle_steps),
            int(p.slope_window),
            int(p.ref_steps),
            int(round(p.start_delay_s / spec.helper_period_s)),
            self.code_lo,
            self.code_hi,
            float(spec.adc.full_scale_codes),
            float(p.recapture_span_codes),
        )

    # build the per-step settings and per-ring PI state, loading any factory peak and slope tables.
    def reset(
        self: PiLock,  # self = controller (mixed units) - heater feedback state and target fraction of the monitor peak - type PiLock
        spec: ControllerSpec,  # spec = spec (mixed units) - controller channel layout, sensor names and allowed actuator ranges - type ControllerSpec
    ) -> None:  # return = None - stores the PI state on self, or raises when start='lock' lacks its tables - type None
        super().reset(spec)
        params = self.params
        shape = (spec.n_batch, spec.n_rings)
        self.cfg = self._packing_ring_step_settings(spec)
        init = helper_broadcast_per_ring(params.init_codes, shape, "init_codes")
        self.init_codes = None if init is None else np.rint(init)      # whole codes, as the compiled port
        peak = helper_broadcast_per_ring(params.peak_codes, shape, "peak_codes")
        monitor_per_heater_code = helper_broadcast_per_ring(params.slope_per_code, shape, "slope_per_code")
        # start='lock' skips MAP, so it needs the factory peak and slope tables.
        if params.start == "lock" and (peak is None or monitor_per_heater_code is None):
            raise ValueError(f"{self.name}: start='lock' needs peak_codes and slope_per_code (the factory table)")
        self.rings = [[_PiRing(int(params.jump_steps),
            int(params.map_buffer)) for _ in range(shape[1])] for _ in range(shape[0])]
        # copy any factory peak and slope into each ring's state.
        for b in range(shape[0]):
            # visit every ring of this world.
            for n in range(shape[1]):
                # without a factory peak, MAP measures it.
                if peak is not None:
                    self.rings[b][n].peak = float(peak[b, n])
                # without a factory slope, MAP measures it.
                if monitor_per_heater_code is not None:
                    self.rings[b][n].slope = float(monitor_per_heater_code[b, n])
        # the first step starts every ring from its handoff code.
        self.first = True
        self.y = np.zeros(shape)

    # run one PI ring step for every world and ring and return the heater codes.
    # axes - B = worlds, N = rings.
    def step(
        self: PiLock,  # self = controller (mixed units) - heater feedback state and target fraction of the monitor peak - type PiLock
        obs: Observation,  # obs = sample (mixed units) - released sensor readings, validity flags and applied settings at the controller edge - type Observation
    ) -> dict[str, np.ndarray]:  # return = commands (codes) - heater command for every world and ring under tx.heater - type dict[str, np.ndarray] holding an int64 ndarray, shape (B, N)
        spec = self._validation_reset_spec()
        y, ok = helper_block_inputs(obs, self.y)
        self.y = y
        u0 = None
        # on the first step each PI starts from the applied heater code or the configured init_codes.
        if self.first:
            # use the applied heater readback when published, otherwise the channel's initial code.
            applied = (np.asarray(obs.sensors["tx.heater.applied"], dtype=float) if "tx.heater.applied" in obs.sensors
                       else np.full((spec.n_batch, spec.n_rings), float(spec.channels["tx.heater"].init)))
            # configured init_codes take precedence over the applied codes.
            u0 = applied if self.init_codes is None else self.init_codes
        # per-ring heater output, the PI start mode and the ADC over-range flags for this step.
        out = np.zeros((spec.n_batch, spec.n_rings), dtype=np.int64)
        start = _START[self.params.start]
        # an unpublished over-range flag means no ring is clipped.
        overrange = (np.asarray(obs.sensors["adc_overrange"], dtype=bool) if "adc_overrange" in obs.sensors
                else np.zeros((spec.n_batch, spec.n_rings), bool))
        # each world's rings carry their own PI state.
        for b in range(spec.n_batch):
            # visit every ring of this world.
            for n in range(spec.n_rings):
                # u0 exists only on the first step, and the PI step reads it only then.
                out[b, n] = int(_helper_pi_ring_step(self.rings[b][n], float(y[b, n]), bool(ok[b, n]), self.first,
                                              0.0 if u0 is None else float(u0[b, n]), start, self.cfg,
                                              bool(overrange[b, n])))
        self.first = False
        return {"tx.heater": out}

    # (B, N) float array of one per-ring state attribute (u, y, peak, slope, st, ...).
    # axes - B = worlds, N = rings.
    def helper_ring_values(
        self: PiLock,  # self = controller (mixed units) - heater feedback state and target fraction of the monitor peak - type PiLock
        attr: str,  # attr = name (1) - per-ring state attribute such as u, y, peak, slope or st - type str
    ) -> np.ndarray:  # return = values (attribute units) - the attribute of every world and ring as floats - type float64 ndarray, shape (B, N)
        return np.array([[float(getattr(r, attr)) for r in row] for row in self.rings])

    # report the PI lock state, peak, slope, error, fall count and heater output of every ring.
    # axes - B = worlds, N = rings.
    def telemetry(
        self: PiLock,  # self = controller (mixed units) - heater feedback state and target fraction of the monitor peak - type PiLock
    ) -> dict[str, np.ndarray]:  # return = telemetry (mixed units) - PI arrays keyed by name - type dict[str, np.ndarray], each shape (B, N)
        # the shared helper forms the same telemetry for the Python and compiled locks.
        return _helper_pi_telemetry(self.params, self.nominal, self.code_lo, self.code_hi, self.helper_ring_values("st"),
                             self.helper_ring_values("u"), self.helper_ring_values("y"), self.helper_ring_values("peak"),
                             self.helper_ring_values("slope"), self.helper_ring_values("lock_cnt"), self.helper_ring_values("n_fall"))


# telemetry of both PiLock forms from the (B, N) state arrays.
# axes - B = worlds, N = rings.
def _helper_pi_telemetry(
    p: PiLock.Params,  # p = params (mixed units) - target fraction and lock_steps for the locked flag - type PiLock.Params
    nominal: NominalModel,  # nominal = nominal (mixed units) - granted nominal model, whose fwhm_pm enables the detuning estimate - type NominalModel
    lo: float,  # lo = u_min (codes) - lowest heater code - type float
    hi: float,  # hi = u_max (codes) - highest heater code - type float
    st: np.ndarray,  # st = state (1) - PI state code of each ring - type float64 ndarray, shape (B, N)
    u: np.ndarray,  # u = u (codes) - heater code held by each ring's integrator - type float64 ndarray, shape (B, N)
    y: np.ndarray,  # y = y (ADC codes) - latest monitor block mean - type float64 ndarray, shape (B, N)
    peak: np.ndarray,  # peak = M_pk (ADC codes) - measured or factory monitor peak, zero when unknown - type float64 ndarray, shape (B, N)
    slope: np.ndarray,  # slope = dy/du (ADC codes per heater code) - set-point slope - type float64 ndarray, shape (B, N)
    lock_cnt: np.ndarray,  # lock_cnt = n_lock (steps) - consecutive readings within lock_tol - type float64 ndarray, shape (B, N)
    n_fall: np.ndarray,  # n_fall = n_fall (1) - number of detected fall-offs - type float64 ndarray, shape (B, N)
) -> dict[str, np.ndarray]:  # return = telemetry (mixed units) - state, locked, detuning_est_pm, integrator, saturation, peak, slope, error and fall count - type dict[str, np.ndarray], each shape (B, N)
    # normalized monitor y/M_pk, NaN until a positive peak is known.
    measured_peak = np.where(peak > 0, peak, np.nan)
    normalized_monitor = y / measured_peak
    if nominal.fwhm_pm:
        # invert the Lorentzian y / M_pk = 1 / (1 + (delta / (FWHM/2))^2)
        detuning_est_pm = 0.5 * nominal.fwhm_pm * np.sqrt(np.maximum(1.0 / np.maximum(normalized_monitor,
            1e-9) - 1.0, 0.0))
    else:
        # without linewidth knowledge the detuning estimate is NaN.
        detuning_est_pm = np.full(u.shape, np.nan)
    # locked needs LOCK and lock_steps readings within lock_tol, and saturation is a clamped LOCK output.
    in_lock_state = st == ST_LOCK
    return {"state": st, "locked": in_lock_state & (lock_cnt >= p.lock_steps), "detuning_est_pm": detuning_est_pm,
        "integrator": u,
            "integrator_saturated": in_lock_state & ((u <= lo) | (u >= hi)), "peak_codes": peak,
                "slope_per_code": slope,
            "error_norm": normalized_monitor - p.fraction, "fall_count": n_fall}


# a per-ring table of the compiled ABI - (N,) floats from None (`default`), a scalar or N values.
# axes - N = rings.
def _helper_broadcast_ring_table(
    v: object,  # v = table (setting units) - None, a scalar or one value per ring, as the Params field holds it - type object
    n: int,  # n = N (1) - number of rings - type int
    name: str,  # name = field (1) - Params field name used in the error message - type str
    default: float,  # default = v_0 (setting units) - value for every ring when v is None - type float
    owner: str,  # owner = name (1) - controller name that prefixes the error message - type str
) -> np.ndarray:  # return = table (setting units) - one value per ring, shared by every world - type float64 ndarray, shape (N,)
    # None gives the default for every ring.
    if v is None:
        return np.full(n, default, dtype=float)
    values = np.asarray(v, dtype=float).ravel()
    # a scalar is shared by every ring.
    if values.size == 1:
        return np.full(n, float(values[0]))
    # any other table must list one value per ring.
    if values.size != n:
        raise ValueError(f"{owner}: {name} needs a scalar or N = {n} values (shared by every world in the "
                         f"compiled ABI)")
    return values


# run PiLock through the compiled ABI, one call per world.
# use the same Params.
# init_codes, peak_codes, and slope_per_code are scalars or per-ring (N,) tables shared across worlds.
# Python PiLock also supports (B, N) tables.
# telemetry reads packed state.
class PiLockCompiled(CompiledController):
    name = "pi_lock_c"

    # resolve and check the PiLock settings, then register the compiled init and step kernels with the declared latency.
    def __init__(
        self: PiLockCompiled,  # self = controller (mixed units) - compiled monitor feedback and register state per world - type PiLockCompiled
        params: Mapping[str, Any] | PiLock.Params | None = None,  # params = params (mixed units) - setting values or a Params instance, or None for defaults - type mapping, PiLock.Params or None
        **overrides: Any,  # overrides = overrides (mixed units) - individual Params fields that replace those in params - type dict of keyword values
    ) -> None:  # return = None - stores the checked settings and compiled entry points on self - type None
        self.params = PiLock._assembly_controller_params(params, overrides)
        _validation_pi_params(self.params, "pi_lock_c")
        super().__init__("pi_lock_c", packing_pi_lock_initial_arrays, helper_pi_lock_compiled_step, latency_ticks=int(self.params.latency_ticks))

    # build the compiled lock from the controller.params mapping.
    @classmethod
    def from_params(
        cls: type[PiLockCompiled],  # cls = factory (1) - class constructed by this factory - type type[PiLockCompiled]
        params: Mapping[str, Any] | None,  # params = params (mixed units) - controller.params setting values, or None for defaults - type mapping or None
    ) -> "PiLockCompiled":  # return = controller (mixed units) - compiled lock built from params - type PiLockCompiled
        # the constructor resolves and checks the settings.
        return cls(params)

    # pack the integer and float settings and the per-ring tables for the compiled kernel, then reset the base.
    def reset(
        self: PiLockCompiled,  # self = controller (mixed units) - compiled monitor feedback and register state per world - type PiLockCompiled
        spec: ControllerSpec,  # spec = spec (mixed units) - controller channel layout, sensor names and allowed actuator ranges - type ControllerSpec
    ) -> None:  # return = None - stores the packed settings and compiled state on self - type None
        p = self.params
        n = spec.n_rings
        cfg = PiLock._packing_ring_step_settings(self, spec)               # sets nominal, law, k_c, t_ratio, code_lo, code_hi
        # start='lock' skips MAP, so it needs the factory peak and slope tables.
        if p.start == "lock" and (p.peak_codes is None or p.slope_per_code is None):
            raise ValueError(f"{self.name}: start='lock' needs peak_codes and slope_per_code (the factory table)")
        init = _helper_broadcast_ring_table(p.init_codes, n, "init_codes", 0.0, self.name)
        # user ints, in p_i64 order from _IP_START - start, law, J, H, K, has_init, lock_steps, settle, W, n_ref, delay
        self.params_i64 = np.concatenate([[_START[p.start], self.law, int(p.jump_steps), int(p.map_buffer),
                                           int(p.fit_half_width), 0 if p.init_codes is None else 1,
                                           int(p.lock_steps), int(p.map_settle_steps), int(p.slope_window),
                                           int(p.ref_steps), int(round(p.start_delay_s / spec.helper_period_s))],
                                          np.rint(init).astype(np.int64)]).astype(np.int64)
        # user floats - the first _N_USER_F entries of the settings tuple, span, then the factory tables
        self.params_f64 = np.concatenate([np.asarray(cfg[:_N_USER_F], dtype=float), [float(p.recapture_span_codes)],
                                          _helper_broadcast_ring_table(p.peak_codes, n, "peak_codes", 0.0, self.name),
                                          _helper_broadcast_ring_table(p.slope_per_code, n, "slope_per_code", math.nan, self.name)])
        super().reset(spec)

    # (B, N) values of per-ring state slot k (a _FS_* slot, or an _IS_* slot with ints=True).
    # axes - B = worlds, N = rings.
    def helper_ring_values(
        self: PiLockCompiled,  # self = controller (mixed units) - compiled monitor feedback and register state per world - type PiLockCompiled
        k: int,  # k = slot (1) - per-ring state slot index, an _FS_* or _IS_* constant - type int
        ints: bool = False,  # ints = ints (1) - read the integer state block instead of the float block - type bool
    ) -> np.ndarray:  # return = values (slot units) - the slot of every world and ring as floats - type float64 ndarray, shape (B, N)
        p_i, _, s_i, s_f = self.state
        n = self.spec.n_rings
        # integer slots come from the integer state block, converted to float.
        if ints:
            # ring i's integer slots follow one leading entry, _IS_PER_RING slots per ring.
            return np.stack([s_i[:, 1 + _IS_PER_RING * i + k] for i in range(n)], axis=1).astype(float)
        # R is the per-ring float stride - _FS_HIST leading slots, J history samples and 2*H MAP-buffer entries.
        R = _FS_HIST + int(p_i[0, _IP_J]) + 2 * int(p_i[0, _IP_H])
        return np.stack([s_f[:, i * R + k] for i in range(n)], axis=1)

    # report the same PI telemetry as PiLock from the packed compiled state.
    # axes - B = worlds, N = rings.
    def telemetry(
        self: PiLockCompiled,  # self = controller (mixed units) - compiled monitor feedback and register state per world - type PiLockCompiled
    ) -> dict[str, np.ndarray]:  # return = telemetry (mixed units) - PI arrays keyed by name - type dict[str, np.ndarray], each shape (B, N)
        # the shared helper forms the same telemetry for the Python and compiled locks.
        return _helper_pi_telemetry(self.params, self.nominal, self.code_lo, self.code_hi,
                             self.helper_ring_values(_IS_STATE, True), self.helper_ring_values(_FS_U), self.helper_ring_values(_FS_Y),
                             self.helper_ring_values(_FS_PEAK), self.helper_ring_values(_FS_SLOPE),
                             self.helper_ring_values(_IS_LOCK_CNT, True), self.helper_ring_values(_IS_N_FALL, True))


assembly_register_controller("pi_lock_c", PiLockCompiled)
