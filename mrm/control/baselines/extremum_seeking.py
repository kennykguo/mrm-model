# maximize the drop-monitor reading with heater probes or sinusoidal dither.
# ExtremumSeekingPO probes centre, centre+delta, and centre-delta.
# ExtremumSeekingSine demodulates a small heater sine, then moves its centre.
# both start on the assigned line's stable branch, using init_codes or the applied heater register.
# _EsRing detects monitor falls, ramps past a guard, and waits for a peak followed by a decline to recover.
# nominal g26's peak is about 9 pm from the fold at bistability ratio about six.
# probes or disturbances can cross that limit, collapse absorption, and send the ring to the cold branch.
# seeking a larger reading can then follow the wrong flank.
# even a stable peak can give poor data modulation.
# see thermal/control notes C5.
# low-power runs without bistability converge more smoothly.
# in the recorded nominal run, es_sine never falls and parks at the drop peak after 100–160 ms.
# es_po falls once on rings 4–7, then remains near the peak.
# these are case results, not guarantees.
# read each controller's _helper_update_ring for its law and class comments for numerical details.
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from mrm.control.api import BaseController, ControllerSpec, Observation
from mrm.control.baselines.pi_lock import helper_block_inputs, helper_broadcast_per_ring
from mrm.control.registry import assembly_register_controller

__all__ = ["ExtremumSeekingPO", "ExtremumSeekingSine", "E_RUN", "E_RECAPTURE", "E_FAULT"]

E_RUN, E_RECAPTURE, E_FAULT = 3, 4, 5      # LOCK / RECAPTURE / FAULT numbering of pi_lock


# shared parts

@dataclass
class _CommonParams:
    init_codes: object = None           # hand-off heater code(s) - None = tx.heater.applied
    fall_frac: float = 0.35             # fall-off - drop > fall_frac * DC within jump_steps steps ...
    fall_level: float = 0.4             # ... to below fall_level * DC
    jump_steps: int = 3                 # length of the fall-off history, steps
    guard_codes: float = 300.0          # the recapture ignores captures below u_fall + guard_codes
    recapture_step_codes: float = 32.0
    recapture_span_codes: float = 8000.0   # the recapture gives up this far above the guard (-> FAULT)
    recapture_level: float = 0.3        # the recapture ends once the monitor peaked above level * DC ...
    recapture_drop: float = 0.02        # ... and fell back by this fraction
    latency_ticks: int = 0


# Per-ring state, with the fall-off detection and recapture shared by both ES forms.
class _EsRing:

    def __init__(
        self: _EsRing,
        J,
    ) -> None:
        self.st = E_RUN
        self.u = 0.0
        self.y_dc = 0.0
        self.hist = []
        self.J = J
        self.u_guard = 0.0
        self.y_seen = 0.0
        self.n_fall = 0

    # add a block mean to the fall-off history (newest first, J entries).
    def helper_push_history(
        self: _EsRing,
        y,
    ) -> None:  # return = None - add a block mean to the fall-off history (newest first, J entries) - type None
        self.hist.insert(0, y)
        del self.hist[self.J:]

    # True when y fell by more than fall_frac x DC below the recent maximum and is below fall_level x DC.
    def validation_fall_detected(
        self: _EsRing,
        y,
        p,
    ) -> bool:
        if not self.hist or self.y_dc <= 0.0:
            return False
        return (max(self.hist) - y) > p.fall_frac * self.y_dc and y < p.fall_level * self.y_dc

    def helper_start_recapture(
        self: _EsRing,
        p,
    ) -> None:
        self.st = E_RECAPTURE
        self.n_fall += 1
        self.u_guard = self.u + p.guard_codes
        self.y_seen = 0.0

    # one RECAPTURE step - True when the ring is red of the peak again.
    def helper_recapture_step(
        self: _EsRing,
        y,
        p,
        hi,
    ) -> bool:
        if self.u >= self.u_guard and y > self.y_seen:
            self.y_seen = y
        if self.y_seen > p.recapture_level * self.y_dc and y < (1.0 - p.recapture_drop) * self.y_seen:
            self.st = E_RUN
            return True
        if self.u >= hi or self.u >= self.u_guard + p.recapture_span_codes:
            self.st = E_FAULT                    # give up - back to the code at the fall (see pi_lock)
            self.u = self.u_guard - p.guard_codes
        else:
            self.u = min(self.u + p.recapture_step_codes, hi)
        return False


# share handoff, monitor block means, per-ring updates, recovery, and telemetry.
# subclasses supply _assembly_ring_state, _helper_start_ring, _helper_restart_probe, _helper_heater_command, and _helper_update_ring.
# missing or invalid samples hold state.
# all outputs are rounded and clipped to heater code limits.
class _EsBase(BaseController):
    def __init__(
        self: _EsBase,
        params=None,
        **overrides,
    ) -> None:
        super().__init__(params, **overrides)
        self.latency_ticks = int(self.params.latency_ticks)

    def reset(
        self: _EsBase,
        spec: ControllerSpec,  # spec = spec (mixed units) - controller channel layout, sensor names and allowed actuator ranges - type ControllerSpec
    ) -> None:
        super().reset(spec)
        shape = (spec.n_batch, spec.n_rings)
        self.code_lo, self.code_hi = float(spec.heater_dac.code_min), float(spec.heater_dac.code_max)
        self.init_codes = helper_broadcast_per_ring(self.params.init_codes, shape, "init_codes")
        self.rings = [[self._assembly_ring_state() for _ in range(shape[1])] for _ in range(shape[0])]
        self.first = True
        self.y = np.zeros(shape)

    def step(
        self: _EsBase,
        obs: Observation,
    ) -> dict[str, np.ndarray]:
        spec = self._validation_reset_spec()
        y, ok = helper_block_inputs(obs, self.y)
        self.y = y
        if self.first:
            applied = (np.asarray(obs.sensors["tx.heater.applied"], dtype=float) if "tx.heater.applied" in obs.sensors
                       else np.full((spec.n_batch, spec.n_rings), float(spec.channels["tx.heater"].init)))
            u0 = applied if self.init_codes is None else self.init_codes
            for b in range(spec.n_batch):
                for n in range(spec.n_rings):
                    self._helper_start_ring(self.rings[b][n], float(u0[b, n]), n)
            self.first = False
        out = np.zeros((spec.n_batch, spec.n_rings), dtype=np.int64)
        for b in range(spec.n_batch):
            for n in range(spec.n_rings):
                ring_state = self.rings[b][n]
                if ok[b, n]:
                    monitor_code = float(y[b, n])
                    if ring_state.st == E_RUN and ring_state.validation_fall_detected(monitor_code, self.params):
                        ring_state.helper_start_recapture(self.params)
                    elif ring_state.st == E_RECAPTURE:
                        if ring_state.helper_recapture_step(monitor_code, self.params, self.code_hi):
                            self._helper_restart_probe(ring_state)
                    elif ring_state.st == E_RUN:
                        self._helper_update_ring(ring_state, monitor_code)
                    ring_state.helper_push_history(monitor_code)
                out[b, n] = int(np.rint(min(max(self._helper_heater_command(ring_state), self.code_lo), self.code_hi)))
        return {"tx.heater": out}

    def helper_ring_values(
        self: _EsBase,
        attr,
    ) -> np.ndarray:
        return np.array([[float(getattr(r, attr)) for r in row] for row in self.rings])

    def telemetry(self: _EsBase) -> dict[str, np.ndarray]:
        st = self.helper_ring_values("st")
        u = self.helper_ring_values("u")
        run = st == E_RUN
        return {"state": st, "locked": run & (self.helper_ring_values("conv") > 0), "detuning_est_pm": np.full(st.shape,
                np.nan), "integrator": u, "integrator_saturated": run & ((u <= self.code_lo) | (u >= self.code_hi)),
                "dc_codes": self.helper_ring_values("y_dc"), "fall_count": self.helper_ring_values("n_fall")}


# perturb and observe

class _PoRing(_EsRing):
    def __init__(
        self: _PoRing,  # self = ring (mixed units) - accumulated readings at the three heater levels for one ring - type _PoRing
        J,
    ) -> None:
        super().__init__(J)
        self.k = 0             # step within the round
        self.acc = [0.0, 0.0, 0.0]
        self.conv = 0


# probe three heater levels and seek the largest drop-monitor reading.
# rounds dwell at u, u+delta, and u-delta for settle_steps+avg_steps each.
# discard initial settling blocks and average the rest.
# argmax picks the best probe.
# default newton uses slope/curvature.
# a disturbance during a round can look like a gradient.
# tracking rate is at most max_step/round time.
# recorded controller review, 2026-10-16 — default probes moved about 6 pm near the peak.
# with secant beta and heater_self_ratio=1.132, the 8 ms harness had no falls.
# a 0.4 s engine run
# had one fall on rings 4–7 before 40 ms, then parked near -0.3 to -1.4 pm with 13.0–13.2 dB OMA penalty.
# with earlier tangent beta and ratio 1.158, falls were more frequent and some rings parked about 1 nm blue.
# fold crossing was sensitive to roughly 2% changes in tuning/droop.
# see test_ctrl_a_es.py and runs/params_fix/es_long.log.
# these are historical case results, not guarantees.
@assembly_register_controller("es_po")
class ExtremumSeekingPO(_EsBase):
    name = "es_po"

    @dataclass
    class Params(_CommonParams):
        delta_codes: float = 16.0        # probe offset (g26 - ~6 pm at the peak, where there is no relief)
        settle_steps: int = 4            # discarded steps after each probe change (thermal settling)
        avg_steps: int = 4               # averaged steps per probe
        mode: str = "newton"             # argmax | newton
        gain: float = 0.5                # newton damping
        max_step_codes: float = 32.0
        curv_floor_frac: float = 2e-4    # |y+ + y- - 2 y0| floor, fraction of the DC level
        conv_codes: float = 4.0          # |move| below this -> telemetry 'locked'

    def __init__(
        self: ExtremumSeekingPO,  # self = controller (mixed units) - monitor readings at three heater levels per probe round - type ExtremumSeekingPO
        params=None,
        **overrides,
    ) -> None:
        super().__init__(params, **overrides)
        if self.params.mode not in ("argmax", "newton"):
            raise ValueError(f"{self.name}: mode must be argmax | newton")

    def _assembly_ring_state(
        self: ExtremumSeekingPO,  # self = controller (mixed units) - monitor readings at three heater levels per probe round - type ExtremumSeekingPO
    ):
        return _PoRing(int(self.params.jump_steps))

    def _helper_start_ring(
        self: ExtremumSeekingPO,  # self = controller (mixed units) - monitor readings at three heater levels per probe round - type ExtremumSeekingPO
        r,
        u0,
        n,
    ) -> None:
        r.u = u0

    def _helper_restart_probe(
        self: ExtremumSeekingPO,  # self = controller (mixed units) - monitor readings at three heater levels per probe round - type ExtremumSeekingPO
        r,
    ) -> None:
        r.k = 0
        r.acc = [0.0, 0.0, 0.0]

    def _helper_heater_command(
        self: ExtremumSeekingPO,  # self = controller (mixed units) - monitor readings at three heater levels per probe round - type ExtremumSeekingPO
        r,
    ):
        if r.st != E_RUN:
            return r.u
        p = self.params
        phase = r.k // (p.settle_steps + p.avg_steps)
        return r.u + (0.0, p.delta_codes, -p.delta_codes)[min(phase, 2)]

    # average three probes, then take a bounded argmax or damped Newton move.
    # curvature is y_plus+y_minus-2*y_centre.
    # when sufficiently negative, move=gain*(y_plus-y_minus)*delta/(2*abs(curvature)).
    # otherwise move toward the larger probe.
    # curv_floor_frac, gain, and max_step_codes are design hyperparameters.
    # reset probe sums each round.
    def _helper_update_ring(
        self: ExtremumSeekingPO,  # self = controller (mixed units) - monitor readings at three heater levels per probe round - type ExtremumSeekingPO
        r,
        y,
    ) -> None:  # return = None - average three probes, then take a bounded argmax or damped Newton move - type None
        params = self.params
        dwell = params.settle_steps + params.avg_steps
        phase, dwell_step = divmod(r.k, dwell)
        if dwell_step >= params.settle_steps:
            r.acc[phase] += y
        if phase == 0 and dwell_step == dwell - 1:
            r.y_dc = r.acc[0] / params.avg_steps
        r.k += 1
        if r.k == 3 * dwell:
            y0, upper_probe, lower_probe = (a / params.avg_steps for a in r.acc)
            if params.mode == "argmax":
                move = (0.0, params.delta_codes, -params.delta_codes)[int(np.argmax([y0, upper_probe, lower_probe]))]
            else:
                curvature = upper_probe + lower_probe - 2.0 * y0
                floor = params.curv_floor_frac * max(y0, 1.0)
                if curvature < -floor:
                    move = params.gain * (upper_probe - lower_probe) * params.delta_codes / (2.0 * -curvature)
                else:
                    move = params.max_step_codes * (1.0 if upper_probe > lower_probe else -1.0)
            move = min(max(move, -params.max_step_codes), params.max_step_codes)
            r.conv = 1 if abs(move) < params.conv_codes else 0
            r.u = min(max(r.u + move, self.code_lo), self.code_hi)
            r.k = 0
            r.acc = [0.0, 0.0, 0.0]


# sinusoidal extremum seeking

class _SineRing(_EsRing):
    def __init__(
        self: _SineRing,  # self = ring (mixed units) - probe phase and filtered monitor signal for one ring - type _SineRing
        J,
    ) -> None:
        super().__init__(J)
        self.k = 0
        self.y_lp = 0.0
        self.xi_lp = 0.0
        self.conv = 0


# seek the drop-monitor peak using sinusoidal extremum-seeking control.
# apply u=u_hat+A*sin(omega*k).
# high-pass the monitor through J_hp=J-J_lp, then demodulate
# xi=J_hp*sin(omega*k-phase)/J_lp.
# adjust u_hat by gain_codes*xi.
# normalization removes a common
# laser-power scale.
# phase compensates thermal/sample lag.
# keep loop bandwidth well below dither rate.
# recorded nominal g26 review, 2026-10-16 — the default sine did not reach the fold.
# it approached at 0.77–0.95 pm/ms from +97 to +121 pm, reaching -0.6 to -1.1 pm after 100–160 ms.
# OMA penalty there was about 13 dB.
# shorter runs saw a transient and were labelled drifting in controller_scorecard.md.
# these results describe that run and parameter set.
@assembly_register_controller("es_sine")
class ExtremumSeekingSine(_EsBase):
    name = "es_sine"

    @dataclass
    class Params(_CommonParams):
        amplitude_codes: float = 16.0     # a
        dither_hz: float = 2000.0         # f_d (the PAT-3 dither band is 1 kHz - 1 MHz - << the heater's thermal corner)
        phase_rad: float = 0.35           # phi - plant lag at f_d (13 us pole ~9 deg + sample/ADC delay ~10 deg)
        hpf_hz: float = 200.0             # high-pass corner (J_lp)
        gain_codes: float = 100.0         # u_hat step per unit normalized demodulated signal (loop gain ~gain a/W^2 per step near the peak - 0.008 for W = 450 codes)
        stagger: bool = True              # ring n starts at phase n * 2 pi / N
        conv_tol: float = 2e-4            # |filtered xi| below this -> telemetry 'locked'

    def reset(
        self: ExtremumSeekingSine,  # self = controller (mixed units) - sinusoidal heater probe and its monitor demodulator - type ExtremumSeekingSine
        spec: ControllerSpec,  # spec = spec (mixed units) - controller channel layout, sensor names and allowed actuator ranges - type ControllerSpec
    ) -> None:
        super().reset(spec)
        params = self.params
        controller_period_s = spec.helper_period_s
        self.w = 2.0 * math.pi * params.dither_hz * controller_period_s
        if not 0.0 < self.w < math.pi / 2:
            raise ValueError(f"{self.name}: dither_hz {params.dither_hz} needs at least 4 controller steps per period")
        self.a_lp = 1.0 - math.exp(-2.0 * math.pi * params.hpf_hz * controller_period_s)

    def _assembly_ring_state(
        self: ExtremumSeekingSine,  # self = controller (mixed units) - sinusoidal heater probe and its monitor demodulator - type ExtremumSeekingSine
    ):
        return _SineRing(int(self.params.jump_steps))

    def _helper_start_ring(
        self: ExtremumSeekingSine,  # self = controller (mixed units) - sinusoidal heater probe and its monitor demodulator - type ExtremumSeekingSine
        r,
        u0,
        n,
    ) -> None:
        r.u = u0
        if self.params.stagger:
            r.k = int(round(n * (2.0 * math.pi / self.w) / max(self.spec.n_rings, 1)))

    def _helper_restart_probe(
        self: ExtremumSeekingSine,  # self = controller (mixed units) - sinusoidal heater probe and its monitor demodulator - type ExtremumSeekingSine
        r,
    ) -> None:
        r.y_lp = 0.0

    def _helper_heater_command(
        self: ExtremumSeekingSine,  # self = controller (mixed units) - sinusoidal heater probe and its monitor demodulator - type ExtremumSeekingSine
        r,
    ):
        if r.st != E_RUN:
            return r.u
        return r.u + self.params.amplitude_codes * math.sin(self.w * r.k)

    # filter DC, demodulate the monitor, and update the heater centre.
    # use the previous command's phase with phase_rad compensating plant lag.
    # xi_lp supports lock telemetry.
    # the centre update uses the current normalized xi, not xi_lp.
    # clip the centre to hardware limits.
    def _helper_update_ring(
        self: ExtremumSeekingSine,  # self = controller (mixed units) - sinusoidal heater probe and its monitor demodulator - type ExtremumSeekingSine
        r,
        y,
    ) -> None:  # return = None - filter DC, demodulate the monitor, and update the heater centre - type None
        params = self.params
        if r.y_lp <= 0.0:
            r.y_lp = y
        r.y_lp += self.a_lp * (y - r.y_lp)
        r.y_dc = r.y_lp
        # the block mean of this step answers the command sent at the last step, sin(w k) (plus the plant lag phi)
        xi = (y - r.y_lp) * math.sin(self.w * r.k - params.phase_rad) / max(r.y_lp, 1.0)
        r.xi_lp += self.a_lp * (xi - r.xi_lp)
        r.conv = 1 if abs(r.xi_lp) < params.conv_tol else 0
        r.u = min(max(r.u + params.gain_codes * xi, self.code_lo), self.code_hi)
        r.k += 1
