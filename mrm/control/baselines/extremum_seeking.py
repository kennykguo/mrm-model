# maximize the drop-monitor reading with heater probes or sinusoidal dither.
# ExtremumSeekingPO probes centre, centre+delta, and centre-delta.
# ExtremumSeekingSine demodulates a small heater sine, then moves its centre.
# both start on the assigned line's stable branch, using init_codes or the applied heater register.
# _EsRing detects monitor falls, ramps past a guard, and waits for a peak followed by a decline to recover.
# nominal lightmatter_2026_eight_ring_transmitter's peak is about 9 pm from the fold at bistability ratio about six.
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
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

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

    # start a ring in RUN with zero codes and an empty fall-off history of length J.
    def __init__(
        self: _EsRing,  # self = ring (mixed units) - fall-off history and recapture state for one ring - type _EsRing
        J: int,  # J = J (steps) - length of the fall-off history, jump_steps - type int
    ) -> None:  # return = None - stores the initial state on self - type None
        self.st = E_RUN
        self.u = 0.0
        self.y_dc = 0.0
        self.hist = []
        self.J = J
        # recapture guard, its running maximum and the fall count start at zero.
        self.u_guard = 0.0
        self.y_seen = 0.0
        self.n_fall = 0

    # add a block mean to the fall-off history (newest first, J entries).
    def helper_push_history(
        self: _EsRing,  # self = ring (mixed units) - fall-off history and recapture state for one ring - type _EsRing
        y: float,  # y = y (ADC codes) - monitor block mean of this step - type float
    ) -> None:  # return = None - add a block mean to the fall-off history (newest first, J entries) - type None
        self.hist.insert(0, y)
        del self.hist[self.J:]

    # True when y fell by more than fall_frac x DC below the recent maximum and is below fall_level x DC.
    def validation_fall_detected(
        self: _EsRing,  # self = ring (mixed units) - fall-off history and recapture state for one ring - type _EsRing
        y: float,  # y = y (ADC codes) - monitor block mean of this step - type float
        p: _CommonParams,  # p = params (mixed units) - fall_frac and fall_level of the controller - type _CommonParams
    ) -> bool:  # return = fell (1) - the ring fell off its peak - type bool
        # without history or a DC level no fall can be measured.
        if not self.hist or self.y_dc <= 0.0:
            return False
        # a drop above fall_frac*DC from the recent maximum that ends below fall_level*DC.
        return (max(self.hist) - y) > p.fall_frac * self.y_dc and y < p.fall_level * self.y_dc

    # enter RECAPTURE with a guard guard_codes above the code at the fall.
    def helper_start_recapture(
        self: _EsRing,  # self = ring (mixed units) - fall-off history and recapture state for one ring - type _EsRing
        p: _CommonParams,  # p = params (mixed units) - guard_codes of the controller - type _CommonParams
    ) -> None:  # return = None - updates the ring's state - type None
        self.st = E_RECAPTURE
        self.n_fall += 1
        # the guard lies guard_codes above the code at the fall.
        self.u_guard = self.u + p.guard_codes
        self.y_seen = 0.0

    # one RECAPTURE step - True when the ring is red of the peak again.
    def helper_recapture_step(
        self: _EsRing,  # self = ring (mixed units) - fall-off history and recapture state for one ring - type _EsRing
        y: float,  # y = y (ADC codes) - monitor block mean of this step - type float
        p: _CommonParams,  # p = params (mixed units) - recapture level, drop, step and span of the controller - type _CommonParams
        hi: float,  # hi = u_max (codes) - highest heater code - type float
    ) -> bool:  # return = recaptured (1) - the ring is red of the peak again and back in RUN - type bool
        # only readings above the guard count toward the new maximum.
        if self.u >= self.u_guard and y > self.y_seen:
            self.y_seen = y
        # a rise above recapture_level*DC followed by a recapture_drop decline is the stable side.
        if self.y_seen > p.recapture_level * self.y_dc and y < (1.0 - p.recapture_drop) * self.y_seen:
            self.st = E_RUN
            # the caller restarts the probe for a recaptured ring.
            return True
        # beyond the guard span or the code range, give up.
        if self.u >= hi or self.u >= self.u_guard + p.recapture_span_codes:
            self.st = E_FAULT                    # give up - back to the code at the fall (see pi_lock)
            self.u = self.u_guard - p.guard_codes
        else:
            # otherwise ramp up by recapture_step_codes, at most to the highest code.
            self.u = min(self.u + p.recapture_step_codes, hi)
        return False


# share handoff, monitor block means, per-ring updates, recovery, and telemetry.
# subclasses supply _assembly_ring_state, _helper_start_ring, _helper_restart_probe, _helper_heater_command, and _helper_update_ring.
# missing or invalid samples hold state.
# all outputs are rounded and clipped to heater code limits.
class _EsBase(BaseController):
    # resolve the settings and expose the declared pipeline latency before reset.
    def __init__(
        self: _EsBase,  # self = controller (mixed units) - per-ring extremum-seeking state with fall-off recovery - type _EsBase
        params: Mapping[str, Any] | _CommonParams | None = None,  # params = params (mixed units) - setting values or a Params instance, or None for defaults - type mapping, Params or None
        **overrides: Any,  # overrides = overrides (mixed units) - individual Params fields that replace those in params - type dict of keyword values
    ) -> None:  # return = None - stores the settings and latency_ticks on self - type None
        super().__init__(params, **overrides)
        self.latency_ticks = int(self.params.latency_ticks)

    # read the heater code range and hand-off codes, and build one ring state per world and ring.
    def reset(
        self: _EsBase,  # self = controller (mixed units) - per-ring extremum-seeking state with fall-off recovery - type _EsBase
        spec: ControllerSpec,  # spec = spec (mixed units) - controller channel layout, sensor names and allowed actuator ranges - type ControllerSpec
    ) -> None:  # return = None - stores the per-ring state on self - type None
        super().reset(spec)
        shape = (spec.n_batch, spec.n_rings)
        self.code_lo, self.code_hi = float(spec.heater_dac.code_min), float(spec.heater_dac.code_max)
        self.init_codes = helper_broadcast_per_ring(self.params.init_codes, shape, "init_codes")
        self.rings = [[self._assembly_ring_state() for _ in range(shape[1])] for _ in range(shape[0])]
        # the first step starts every ring from its hand-off code.
        self.first = True
        self.y = np.zeros(shape)

    # start each ring on the first step, then detect falls, recapture or seek on every valid reading.
    # axes - B = worlds, N = rings.
    def step(
        self: _EsBase,  # self = controller (mixed units) - per-ring extremum-seeking state with fall-off recovery - type _EsBase
        obs: Observation,  # obs = sample (mixed units) - released sensor readings, validity flags and applied settings at the controller edge - type Observation
    ) -> dict[str, np.ndarray]:  # return = commands (codes) - heater command for every world and ring under tx.heater - type dict[str, np.ndarray] holding an int64 ndarray, shape (B, N)
        spec = self._validation_reset_spec()
        y, ok = helper_block_inputs(obs, self.y)
        self.y = y
        # on the first step each ring starts from the applied heater code or the configured init_codes.
        if self.first:
            # use the applied heater readback when published, otherwise the channel's initial code.
            applied = (np.asarray(obs.sensors["tx.heater.applied"], dtype=float) if "tx.heater.applied" in obs.sensors
                       else np.full((spec.n_batch, spec.n_rings), float(spec.channels["tx.heater"].init)))
            # configured init_codes take precedence over the applied codes.
            u0 = applied if self.init_codes is None else self.init_codes
            # start every ring of every world.
            for b in range(spec.n_batch):
                # visit every ring of this world.
                for n in range(spec.n_rings):
                    self._helper_start_ring(self.rings[b][n], float(u0[b, n]), n)
            self.first = False
        out = np.zeros((spec.n_batch, spec.n_rings), dtype=np.int64)
        # each world's rings carry their own state.
        for b in range(spec.n_batch):
            # visit every ring of this world.
            for n in range(spec.n_rings):
                ring_state = self.rings[b][n]
                # missing or invalid samples hold the state.
                if ok[b, n]:
                    monitor_code = float(y[b, n])
                    # a fall while seeking starts RECAPTURE.
                    if ring_state.st == E_RUN and ring_state.validation_fall_detected(monitor_code, self.params):
                        ring_state.helper_start_recapture(self.params)
                    # RECAPTURE ramps until the stable side, then restarts the probe.
                    elif ring_state.st == E_RECAPTURE:
                        # a successful recapture restarts the probe from its first phase.
                        if ring_state.helper_recapture_step(monitor_code, self.params, self.code_hi):
                            self._helper_restart_probe(ring_state)
                    # otherwise a running ring takes one seeking update.
                    elif ring_state.st == E_RUN:
                        self._helper_update_ring(ring_state, monitor_code)
                    ring_state.helper_push_history(monitor_code)
                # round and clip the command to the heater code limits.
                out[b, n] = int(np.rint(min(max(self._helper_heater_command(ring_state), self.code_lo), self.code_hi)))
        return {"tx.heater": out}

    # (B, N) float array of one per-ring state attribute.
    # axes - B = worlds, N = rings.
    def helper_ring_values(
        self: _EsBase,  # self = controller (mixed units) - per-ring extremum-seeking state with fall-off recovery - type _EsBase
        attr: str,  # attr = name (1) - per-ring state attribute such as st, u, y_dc, conv or n_fall - type str
    ) -> np.ndarray:  # return = values (attribute units) - the attribute of every world and ring as floats - type float64 ndarray, shape (B, N)
        return np.array([[float(getattr(r, attr)) for r in row] for row in self.rings])

    # report state, convergence, heater code, saturation, DC level and fall count of every ring.
    # axes - B = worlds, N = rings.
    def telemetry(
        self: _EsBase,  # self = controller (mixed units) - per-ring extremum-seeking state with fall-off recovery - type _EsBase
    ) -> dict[str, np.ndarray]:  # return = telemetry (mixed units) - extremum-seeking arrays keyed by name - type dict[str, np.ndarray], each shape (B, N)
        st = self.helper_ring_values("st")
        u = self.helper_ring_values("u")
        # locked means RUN with a converged probe, and saturation means RUN at a code limit.
        run = st == E_RUN
        return {"state": st, "locked": run & (self.helper_ring_values("conv") > 0), "detuning_est_pm": np.full(st.shape,
                np.nan), "integrator": u, "integrator_saturated": run & ((u <= self.code_lo) | (u >= self.code_hi)),
                "dc_codes": self.helper_ring_values("y_dc"), "fall_count": self.helper_ring_values("n_fall")}


# perturb and observe

class _PoRing(_EsRing):
    # add the probe-round step, the three probe sums and the convergence flag to the shared ring state.
    def __init__(
        self: _PoRing,  # self = ring (mixed units) - accumulated readings at the three heater levels for one ring - type _PoRing
        J: int,  # J = J (steps) - length of the fall-off history, jump_steps - type int
    ) -> None:  # return = None - stores the initial state on self - type None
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
# see test_ctrl_a_es.py and runs/device-parameter-fix-tests/es_long.log.
# these are historical case results, not guarantees.
@assembly_register_controller("es_po")
class ExtremumSeekingPO(_EsBase):
    name = "es_po"

    @dataclass
    class Params(_CommonParams):
        delta_codes: float = 16.0        # probe offset (lightmatter_2026_eight_ring_transmitter - ~6 pm at the peak, where there is no relief)
        settle_steps: int = 4            # discarded steps after each probe change (thermal settling)
        avg_steps: int = 4               # averaged steps per probe
        mode: str = "newton"             # argmax | newton
        gain: float = 0.5                # newton damping
        max_step_codes: float = 32.0
        curv_floor_frac: float = 2e-4    # |y+ + y- - 2 y0| floor, fraction of the DC level
        conv_codes: float = 4.0          # |move| below this -> telemetry 'locked'

    # resolve the settings and refuse an unknown move mode.
    def __init__(
        self: ExtremumSeekingPO,  # self = controller (mixed units) - monitor readings at three heater levels per probe round - type ExtremumSeekingPO
        params: Mapping[str, Any] | ExtremumSeekingPO.Params | None = None,  # params = params (mixed units) - setting values or a Params instance, or None for defaults - type mapping, ExtremumSeekingPO.Params or None
        **overrides: Any,  # overrides = overrides (mixed units) - individual Params fields that replace those in params - type dict of keyword values
    ) -> None:  # return = None - stores the checked settings on self - type None
        super().__init__(params, **overrides)
        # only the argmax and newton moves are implemented.
        if self.params.mode not in ("argmax", "newton"):
            raise ValueError(f"{self.name}: mode must be argmax | newton")

    # one perturb-and-observe ring state with this controller's fall-off history length.
    def _assembly_ring_state(
        self: ExtremumSeekingPO,  # self = controller (mixed units) - monitor readings at three heater levels per probe round - type ExtremumSeekingPO
    ) -> _PoRing:  # return = ring (mixed units) - new perturb-and-observe ring state - type _PoRing
        # the history holds jump_steps block means.
        return _PoRing(int(self.params.jump_steps))

    # start the probe centre at the hand-off code.
    def _helper_start_ring(
        self: ExtremumSeekingPO,  # self = controller (mixed units) - monitor readings at three heater levels per probe round - type ExtremumSeekingPO
        r: _PoRing,  # r = ring (mixed units) - state of the ring being started - type _PoRing
        u0: float,  # u0 = u_0 (codes) - hand-off heater code - type float
        n: int,  # n = n (1) - ring index, unused by perturb and observe - type int
    ) -> None:  # return = None - sets the ring's centre code - type None
        r.u = u0

    # restart the probe round after a recapture.
    def _helper_restart_probe(
        self: ExtremumSeekingPO,  # self = controller (mixed units) - monitor readings at three heater levels per probe round - type ExtremumSeekingPO
        r: _PoRing,  # r = ring (mixed units) - state of the recaptured ring - type _PoRing
    ) -> None:  # return = None - clears the round step and probe sums - type None
        r.k = 0
        r.acc = [0.0, 0.0, 0.0]

    # heater command of this step - the centre plus the current probe offset while running.
    def _helper_heater_command(
        self: ExtremumSeekingPO,  # self = controller (mixed units) - monitor readings at three heater levels per probe round - type ExtremumSeekingPO
        r: _PoRing,  # r = ring (mixed units) - state of the ring - type _PoRing
    ) -> float:  # return = u (codes) - unclipped heater command - type float
        # outside RUN the recapture code is applied without a probe.
        if r.st != E_RUN:
            return r.u
        p = self.params
        # each round dwells at u, u + delta and u - delta for settle_steps + avg_steps each.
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
        r: _PoRing,  # r = ring (mixed units) - state of the running ring - type _PoRing
        y: float,  # y = y (ADC codes) - monitor block mean of this step - type float
    ) -> None:  # return = None - average three probes, then take a bounded argmax or damped Newton move - type None
        params = self.params
        # the round step selects the probe phase and the step within its dwell.
        dwell = params.settle_steps + params.avg_steps
        phase, dwell_step = divmod(r.k, dwell)
        # discard the settling blocks and sum the rest.
        if dwell_step >= params.settle_steps:
            r.acc[phase] += y
        # the centre-probe average at the end of its dwell is the DC level for fall detection.
        if phase == 0 and dwell_step == dwell - 1:
            # mean of the avg_steps centre readings.
            r.y_dc = r.acc[0] / params.avg_steps
        r.k += 1
        # a completed round of three dwells moves the centre.
        if r.k == 3 * dwell:
            # probe averages at u, u + delta and u - delta.
            y0, upper_probe, lower_probe = (a / params.avg_steps for a in r.acc)
            # argmax moves to the best probe.
            if params.mode == "argmax":
                move = (0.0, params.delta_codes, -params.delta_codes)[int(np.argmax([y0, upper_probe, lower_probe]))]
            else:
                # curvature = y_plus + y_minus - 2*y_centre, with a floor of curv_floor_frac of the DC level.
                curvature = upper_probe + lower_probe - 2.0 * y0
                floor = params.curv_floor_frac * max(y0, 1.0)
                # a sufficiently negative curvature allows the damped Newton move.
                if curvature < -floor:
                    # move = gain*(y_plus - y_minus)*delta/(2*abs(curvature)).
                    move = params.gain * (upper_probe - lower_probe) * params.delta_codes / (2.0 * -curvature)
                else:
                    # otherwise move a full step toward the larger probe.
                    move = params.max_step_codes * (1.0 if upper_probe > lower_probe else -1.0)
            # bound the move to max_step_codes, flag convergence for small moves, and clip the centre.
            move = min(max(move, -params.max_step_codes), params.max_step_codes)
            # a move smaller than conv_codes marks the ring converged for the locked telemetry.
            r.conv = 1 if abs(move) < params.conv_codes else 0
            r.u = min(max(r.u + move, self.code_lo), self.code_hi)
            # reset the probe sums for the next round.
            r.k = 0
            r.acc = [0.0, 0.0, 0.0]


# sinusoidal extremum seeking

class _SineRing(_EsRing):
    # add the dither step, the low-pass monitor and demodulator states and the convergence flag to the shared ring state.
    def __init__(
        self: _SineRing,  # self = ring (mixed units) - probe phase and filtered monitor signal for one ring - type _SineRing
        J: int,  # J = J (steps) - length of the fall-off history, jump_steps - type int
    ) -> None:  # return = None - stores the initial state on self - type None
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
# recorded nominal lightmatter_2026_eight_ring_transmitter review, 2026-10-16 — the default sine did not reach the fold.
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

    # convert the dither and high-pass frequencies to per-step quantities for this controller period.
    def reset(
        self: ExtremumSeekingSine,  # self = controller (mixed units) - sinusoidal heater probe and its monitor demodulator - type ExtremumSeekingSine
        spec: ControllerSpec,  # spec = spec (mixed units) - controller channel layout, sensor names and allowed actuator ranges - type ControllerSpec
    ) -> None:  # return = None - stores the dither phase step and filter weight on self - type None
        super().reset(spec)
        params = self.params
        # dither phase step per controller period, omega = 2*pi*dither_hz*T.
        controller_period_s = spec.helper_period_s
        self.w = 2.0 * math.pi * params.dither_hz * controller_period_s
        # the dither needs at least four controller steps per period.
        if not 0.0 < self.w < math.pi / 2:
            raise ValueError(f"{self.name}: dither_hz {params.dither_hz} needs at least 4 controller steps per period")
        # first-order low-pass weight 1 - exp(-2*pi*hpf_hz*T) for the DC and demodulator filters.
        self.a_lp = 1.0 - math.exp(-2.0 * math.pi * params.hpf_hz * controller_period_s)

    # one sinusoidal ring state with this controller's fall-off history length.
    def _assembly_ring_state(
        self: ExtremumSeekingSine,  # self = controller (mixed units) - sinusoidal heater probe and its monitor demodulator - type ExtremumSeekingSine
    ) -> _SineRing:  # return = ring (mixed units) - new sinusoidal ring state - type _SineRing
        # the history holds jump_steps block means.
        return _SineRing(int(self.params.jump_steps))

    # start the centre at the hand-off code, staggering each ring's dither phase when configured.
    def _helper_start_ring(
        self: ExtremumSeekingSine,  # self = controller (mixed units) - sinusoidal heater probe and its monitor demodulator - type ExtremumSeekingSine
        r: _SineRing,  # r = ring (mixed units) - state of the ring being started - type _SineRing
        u0: float,  # u0 = u_0 (codes) - hand-off heater code - type float
        n: int,  # n = n (1) - ring index, which sets the staggered start phase - type int
    ) -> None:  # return = None - sets the ring's centre code and dither step - type None
        r.u = u0
        # with stagger, ring n starts at phase n*2*pi/N.
        if self.params.stagger:
            # the dither period is 2*pi/omega steps, divided among the rings.
            r.k = int(round(n * (2.0 * math.pi / self.w) / max(self.spec.n_rings, 1)))

    # restart the DC filter after a recapture.
    def _helper_restart_probe(
        self: ExtremumSeekingSine,  # self = controller (mixed units) - sinusoidal heater probe and its monitor demodulator - type ExtremumSeekingSine
        r: _SineRing,  # r = ring (mixed units) - state of the recaptured ring - type _SineRing
    ) -> None:  # return = None - clears the low-pass monitor so the next reading reseeds it - type None
        r.y_lp = 0.0

    # heater command of this step - the centre plus the dither while running.
    def _helper_heater_command(
        self: ExtremumSeekingSine,  # self = controller (mixed units) - sinusoidal heater probe and its monitor demodulator - type ExtremumSeekingSine
        r: _SineRing,  # r = ring (mixed units) - state of the ring - type _SineRing
    ) -> float:  # return = u (codes) - unclipped heater command - type float
        # outside RUN the recapture code is applied without a dither.
        if r.st != E_RUN:
            return r.u
        # u = u_hat + A*sin(omega*k).
        return r.u + self.params.amplitude_codes * math.sin(self.w * r.k)

    # filter DC, demodulate the monitor, and update the heater centre.
    # use the previous command's phase with phase_rad compensating plant lag.
    # xi_lp supports lock telemetry.
    # the centre update uses the current normalized xi, not xi_lp.
    # clip the centre to hardware limits.
    def _helper_update_ring(
        self: ExtremumSeekingSine,  # self = controller (mixed units) - sinusoidal heater probe and its monitor demodulator - type ExtremumSeekingSine
        r: _SineRing,  # r = ring (mixed units) - state of the running ring - type _SineRing
        y: float,  # y = y (ADC codes) - monitor block mean of this step - type float
    ) -> None:  # return = None - filter DC, demodulate the monitor, and update the heater centre - type None
        params = self.params
        # an empty filter is seeded with this reading.
        if r.y_lp <= 0.0:
            r.y_lp = y
        # low-pass DC level y_lp, which also serves fall detection.
        r.y_lp += self.a_lp * (y - r.y_lp)
        r.y_dc = r.y_lp
        # the block mean of this step answers the command sent at the last step, sin(w k) (plus the plant lag phi)
        xi = (y - r.y_lp) * math.sin(self.w * r.k - params.phase_rad) / max(r.y_lp, 1.0)
        # xi_lp supports the locked telemetry, which needs |xi_lp| below conv_tol.
        r.xi_lp += self.a_lp * (xi - r.xi_lp)
        # a filtered xi below conv_tol marks the ring converged.
        r.conv = 1 if abs(r.xi_lp) < params.conv_tol else 0
        r.u = min(max(r.u + params.gain_codes * xi, self.code_lo), self.code_hi)
        r.k += 1
