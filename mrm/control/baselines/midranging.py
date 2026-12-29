# hold the monitor with fast bias corrections while the heater restores bias headroom.
# use PiLock for mapping, heater lock, fall detection, and recapture.
# hold bias at the window centre.
# wait for lock_steps inside lock_tol, then measure monitor sensitivity to +/-id_bias_codes.
# after recapture, let heater PI settle again before bias takes over — bias range is too small to bridge the offset from the recovery point to the target.
# inner bias loop — b=clip(b-inner_gain*(y-f*peak)/s_b, bias_window).
# outer heater loop — u=u+outer_gain*(s_b/s_h)*(b-b_mid).
# s_b is measured monitor slope per bias code.
# s_h is the MAP slope per heater code.
# the fast loop corrects monitor error.
# the slow loop moves heater in the direction that returns bias to midrange.
# both use clamped previous outputs.
# gains are controller hyperparameters.
# when saturation_fallback is enabled, heater PI also corrects error at a bias-window rail.
# require tx.bias to be owned by the controller.
# see thermal/control notes C13 for dual-actuator limits.
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from mrm.control.api import ControllerSpec, Observation
from mrm.control.baselines.pi_lock import (ST_LOCK, PiLock, _helper_pi_error, _helper_pi_ring_step, helper_block_inputs, _START)
from mrm.control.registry import assembly_register_controller

__all__ = ["MidRanging", "M_ID_PLUS", "M_ID_MINUS", "M_RUN"]

M_ID_PLUS, M_ID_MINUS, M_RUN = 0, 1, 2      # bias identification +, identification -, mid-ranging running


# write tx.heater and tx.bias with bias-fast/heater-slow control.
# telemetry adds bias_codes, measured bias_slope_per_code, mid_state, and bias_offset_codes to PiLock.
# mid_state zero/one identifies the bias slope.
# two means both loops are running.
# lightmatter_2026_eight_ring_transmitter limits measured by test_ctrl_a_midrange.py — a 0.2 V bias step moves detuning only about 0.1–0.5 pm because FCA-induced heating cancels much of the electro-optic shift.
# bias also changes loss.
# its measured slope can therefore hold monitor power by changing loss rather than detuning, and can even be positive for some rings.
# the default 1.0–2.2 V window around 1.6 V costs OMA versus the 1.05 V relOMA optimum.
# without heater-PI fallback, slow recentering can supply only about 0.75 codes/update, roughly ten times too little for nearby heater cycle.
# recorded errors reached 470 pm.
# fallback restores heater correction when bias authority is exhausted.
# outer_gain defaults to 1/50 per update, well below inner gain.
@assembly_register_controller("midranging")
class MidRanging(PiLock):
    name = "midranging"

    @dataclass
    class Params(PiLock.Params):
        bias_mid_v: float = 1.6            # middle of the bias window (V, printed axis 1.0-3.75 V)
        bias_range_v: float = 0.6          # half width of the window the inner loop may use
        id_bias_codes: float = 300.0       # identification step (0.2 V)
        id_steps: int = 20                 # steps per identification half (second half averaged)
        inner_gain: float = 0.5            # bias Newton gain per step
        outer_gain: float = 0.02           # heater re-centring gain per step
        saturation_fallback: bool = True   # bias at a rail - the heater also runs the PI on the error (comments)

    # require a controller-owned bias, convert the bias window to codes, and start every ring at midrange in identification.
    def reset(
        self: MidRanging,  # self = controller (mixed units) - fast bias correction and slower heater correction for each ring - type MidRanging
        spec: ControllerSpec,  # spec = spec (mixed units) - controller channel layout, sensor names and allowed actuator ranges - type ControllerSpec
    ) -> None:  # return = None - stores the PI and bias-loop state on self, or raises for an unusable bias channel or window - type None
        # the inner loop writes tx.bias, so the controller must own that channel.
        if spec.bindings.get("tx.bias") != "controller":
            raise ValueError(f"{self.name}: needs controller_interface.bind.tx.bias: controller")
        super().reset(spec)
        params = self.params
        # bias volts per code over the DAC's physical range, defaulting to the printed 1.0-3.75 V axis.
        bias_dac = spec.bias_dac
        v_lo, v_hi = (bias_dac.phys_min or 1.0), (bias_dac.phys_max or 3.75)
        lsb = (v_hi - v_lo) / bias_dac.code_max
        # window centre and half width in bias codes, limited to the DAC code range.
        self.b_mid = float(round((params.bias_mid_v - v_lo) / lsb))
        half = params.bias_range_v / lsb
        self.b_lo = max(0.0, self.b_mid - half)
        self.b_hi = min(float(bias_dac.code_max), self.b_mid + half)
        # both identification steps must stay inside the bias window.
        if self.b_mid - params.id_bias_codes < self.b_lo or self.b_mid + params.id_bias_codes > self.b_hi:
            raise ValueError(f"{self.name}: id_bias_codes {params.id_bias_codes} exceeds the bias window")
        # every ring starts at bias midrange in the first identification phase, with no measured slope.
        shape = (spec.n_batch, spec.n_rings)
        self.b = np.full(shape, self.b_mid)
        self.mstate = np.full(shape, M_ID_PLUS, np.int64)
        self.mcount = np.zeros(shape, np.int64)
        self.macc = np.zeros(shape)
        # the bias slope is unknown until identification measures it.
        self.y_plus = np.zeros(shape)
        self.s_b = np.full(shape, np.nan)
        self.resettle = np.zeros(shape, bool)     # after a fall - the PI settles at the set-point before RUN again

    # use heater PI until settled, identify bias sensitivity, then run inner/outer loops.
    # average each identification step's second half.
    # retain the heater MAP slope for unit conversion.
    # continue PI fall detection while the two loops run.
    # reset bias to midrange during acquisition/recovery.
    # keep lock telemetry and monitor history current after replacing the PI update with midranging.
    # missing, invalid, or inactive samples follow PiLock's hold behavior.
    # axes - B = worlds, N = rings.
    def step(
        self: MidRanging,  # self = controller (mixed units) - fast bias correction and slower heater correction for each ring - type MidRanging
        obs: Observation,  # obs = sample (mixed units) - released sensor readings, validity flags and applied settings at the controller edge - type Observation
    ) -> dict[str, np.ndarray]:  # return = commands (codes) - heater codes under tx.heater and bias codes under tx.bias - type dict[str, np.ndarray] of int64 arrays, shape (B, N)
        spec = self._validation_reset_spec()
        params = self.params
        y, ok = helper_block_inputs(obs, self.y)
        self.y = y
        u0 = None
        # on the first step each PI starts from the applied heater code or the configured init_codes.
        if self.first:
            # use the applied heater readback when published, otherwise the channel's initial code.
            applied = (
                np.asarray(obs.sensors["tx.heater.applied"], dtype=float)
                if "tx.heater.applied" in obs.sensors
                else np.full((spec.n_batch, spec.n_rings), float(spec.channels["tx.heater"].init))
            )
            # configured init_codes take precedence over the applied codes.
            u0 = applied if self.init_codes is None else self.init_codes
        # per-ring heater output, the PI start mode and the ADC over-range flags for this step.
        out_h = np.zeros((spec.n_batch, spec.n_rings), dtype=np.int64)
        start = _START[params.start]
        # an unpublished over-range flag means no ring is clipped.
        overrange = (
            np.asarray(obs.sensors["adc_overrange"], dtype=bool)
            if "adc_overrange" in obs.sensors
            else np.zeros((spec.n_batch, spec.n_rings), bool)
        )
        target_fraction = params.fraction
        # the second half of each identification phase is averaged.
        half = params.id_steps // 2
        # each world's rings carry their own PI state and mid-ranging loops.
        for bb in range(spec.n_batch):
            # visit every ring of this world.
            for n in range(spec.n_rings):
                ring_state = self.rings[bb][n]
                settling = (
                    ring_state.st == ST_LOCK
                    and (np.isnan(self.s_b[bb, n]) or self.resettle[bb, n])
                    and self.mcount[bb, n] == 0
                    and ring_state.lock_cnt < params.lock_steps
                )
                # the heater PI runs alone outside LOCK, on the first step, without a valid sample, or while settling.
                if ring_state.st != ST_LOCK or self.first or not ok[bb, n] or settling:
                    # u0 exists only on the first step, and the PI step reads it only then.
                    out_h[bb, n] = int(
                        _helper_pi_ring_step(
                            ring_state,
                            float(y[bb, n]),
                            bool(ok[bb, n]),
                            self.first,
                            0.0 if u0 is None else float(u0[bb, n]),
                            start,
                            self.cfg,
                            bool(overrange[bb, n]),
                        )
                    )
                    # reset bias to midrange during acquisition or recovery, and re-identify only an unmeasured slope.
                    if ring_state.st != ST_LOCK:
                        self.b[bb, n] = self.b_mid
                        # a ring with a measured bias slope returns to RUN, otherwise identification restarts.
                        self.mstate[bb, n] = M_ID_PLUS if np.isnan(self.s_b[bb, n]) else M_RUN
                        self.mcount[bb, n] = 0
                        self.macc[bb, n] = 0.0
                        self.resettle[bb, n] = True
                    # the PI produced this ring's output, so the mid-ranging loops do not run.
                    continue
                self.resettle[bb, n] = False  # the PI has settled (or never left) - mid-ranging runs
                monitor_code = float(y[bb, n])
                # the PI's fall-off detection still applies - while running, the PI integrator is replaced
                hmax = max(ring_state.hist[: ring_state.hist_n]) if ring_state.hist_n else monitor_code
                # a fall-off hands the ring back to the PI step and returns bias to midrange.
                if (
                    ring_state.hist_n >= 1
                    and (hmax - monitor_code) > params.fall_frac * ring_state.peak
                    and monitor_code < params.fall_level * ring_state.peak
                ):
                    out_h[bb, n] = int(_helper_pi_ring_step(ring_state, monitor_code, True, False, 0.0, start, self.cfg))
                    self.b[bb, n] = self.b_mid
                    # the PI step produced this ring's output after the fall.
                    continue
                mid_state = self.mstate[bb, n]
                if mid_state in (M_ID_PLUS, M_ID_MINUS):
                    # bias identification - +id_bias_codes, then -id_bias_codes - the second halves averaged
                    self.mcount[bb, n] += 1
                    # accumulate only the second half of the phase.
                    if self.mcount[bb, n] > half:
                        self.macc[bb, n] += monitor_code
                    # a completed phase yields its mean monitor reading.
                    if self.mcount[bb, n] >= params.id_steps:
                        # mean over the id_steps - half averaged readings of this phase.
                        phase_mean = self.macc[bb, n] / (params.id_steps - half)
                        # after the + phase, store its mean and step bias to -id_bias_codes.
                        if mid_state == M_ID_PLUS:
                            # the - phase starts at the negative identification bias.
                            self.y_plus[bb, n] = phase_mean
                            self.b[bb, n] = self.b_mid - params.id_bias_codes
                            self.mstate[bb, n] = M_ID_MINUS
                        else:
                            # after the - phase, s_b = (y_plus - y_minus)/(2*id_bias_codes), then return to midrange and RUN.
                            self.s_b[bb, n] = (self.y_plus[bb, n] - phase_mean) / (2.0 * params.id_bias_codes)
                            self.b[bb, n] = self.b_mid
                            self.mstate[bb, n] = M_RUN
                        self.mcount[bb, n] = 0
                        self.macc[bb, n] = 0.0
                    elif mid_state == M_ID_PLUS and self.mcount[bb, n] == 1:
                        # the first + step applies the positive identification bias.
                        self.b[bb, n] = self.b_mid + params.id_bias_codes
                else:
                    # RUN - bias Newton step (inner), heater re-centring (outer), PI fallback at a bias rail
                    d_monitor_d_bias_code = self.s_b[bb, n]
                    # a zero or non-finite bias slope cannot scale either loop, so bias and heater hold.
                    if d_monitor_d_bias_code != 0.0 and math.isfinite(d_monitor_d_bias_code):
                        # inner bias loop - b = clip(b - inner_gain*(y - f*peak)/s_b, bias_window).
                        bias_step = (
                            -params.inner_gain
                            * (monitor_code - target_fraction * ring_state.peak)
                            / d_monitor_d_bias_code
                        )
                        self.b[bb, n] = min(max(self.b[bb, n] + bias_step, self.b_lo), self.b_hi)
                        # s_h is the PI's MAP slope per heater code when negative and finite, otherwise -1.0.
                        d_monitor_d_heater_code = (
                            ring_state.slope
                            if (ring_state.slope < 0.0 and math.isfinite(ring_state.slope))
                            else -1.0
                        )
                        # outer heater loop - u = u + outer_gain*(s_b/s_h)*(b - b_mid).
                        heater_step = (
                            params.outer_gain
                            * (d_monitor_d_bias_code / d_monitor_d_heater_code)
                            * (self.b[bb, n] - self.b_mid)
                        )
                        ring_state.y = monitor_code
                        heater_error = _helper_pi_error(
                            ring_state, target_fraction, self.law, params.sigma_min, params.sigma_max
                        )
                        # with saturation_fallback, heater PI also corrects the error at a bias-window rail.
                        if params.saturation_fallback and (
                            self.b[bb, n] <= self.b_lo or self.b[bb, n] >= self.b_hi
                        ):
                            # add the PI increment k_c*((e - e_prev) + t_ratio*e) to the heater step.
                            heater_step += self.k_c * (
                                (heater_error - ring_state.e_prev) + self.t_ratio * heater_error
                            )
                        # store the error for the next increment and clamp the heater code to the DAC range.
                        ring_state.e_prev = heater_error
                        ring_state.u = min(max(ring_state.u + heater_step, self.code_lo), self.code_hi)
                    # telemetry 'locked' follows the mid-ranging loop, not the PI's count frozen at the hand-off (only in RUN - during the identification the count must stay, see `settling`)
                    if (
                        ring_state.peak > 0.0
                        and abs(monitor_code / ring_state.peak - target_fraction) < params.lock_tol
                    ):
                        ring_state.lock_cnt += 1
                    else:
                        # a reading outside lock_tol restarts the lock count.
                        ring_state.lock_cnt = 0
                # keep the PI's history (fall detection) current
                for j in range(len(ring_state.hist) - 1, 0, -1):
                    # shift the history by one, newest reading first.
                    ring_state.hist[j] = ring_state.hist[j - 1]
                ring_state.hist[0] = monitor_code
                ring_state.y = monitor_code
                # the history fills up to its length.
                if ring_state.hist_n < len(ring_state.hist):
                    ring_state.hist_n += 1
                out_h[bb, n] = int(np.rint(ring_state.u))
        # later steps no longer apply the start code.
        self.first = False
        return {"tx.heater": out_h, "tx.bias": np.rint(self.b).astype(np.int64)}

    # add the bias code, bias slope, mid-ranging state and bias offset to the PiLock telemetry.
    # axes - B = worlds, N = rings.
    def telemetry(
        self: MidRanging,  # self = controller (mixed units) - fast bias correction and slower heater correction for each ring - type MidRanging
    ) -> dict[str, np.ndarray]:  # return = telemetry (mixed units) - PiLock arrays plus bias_codes, bias_slope_per_code, mid_state and bias_offset_codes - type dict[str, np.ndarray], each shape (B, N)
        telemetry = super().telemetry()
        # the bias offset is the distance from window centre in codes.
        telemetry.update(bias_codes=self.b.copy(), bias_slope_per_code=self.s_b.copy(),
                 mid_state=self.mstate.astype(float), bias_offset_codes=self.b - self.b_mid)
        return telemetry
