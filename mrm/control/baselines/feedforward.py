# add die-temperature feedforward to the drop-monitor PI lock.
# PiLock keeps correcting monitor error through its heater-code state u.
# this controller adds u_ff from a temperature sensor, so the applied code is u+u_ff.
# a rising die temperature reduces needed heater power.
# _physics_feedforward_codes applies that correction through the nominal linear or quadratic heater law.
# use calibrated ff_codes_per_k at a reference code, or nominal dlambda/dT plus heater law/efficiency.
# without either, disable feedforward and run the original PI.
# ff_active reports that choice.
# set a temperature reference separately when each ring enters LOCK, making its first feedforward zero.
# leaving LOCK transfers u_ff into the PI state for a continuous applied code.
# the next lock resets the temperature reference.
# see step for prediction, references, and rail handling.
# lightmatter_2026_eight_ring_transmitter assumes a die sensor about 1 mm from the bank, at 1 kHz with 1 ms latency and 0.0625 K/code.
# it measures die temperature, not optical detuning.
# the die sensor sees a local aggressor through the long-range thermal path.
# the bank's heaters also warm that site.
# treating every reading change as ambient can count heating the PI already corrected.
# extrapolation can amplify quantized slope noise.
# interpolation adds one sensor period of lag.
# feedforward is approximate.
# PI removes residual error.
# tests are in test_ctrl_a_feedforward.py.
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from mrm.control.api import ControllerSpec, Observation
from mrm.control.baselines.pi_lock import ST_LOCK, PiLock
from mrm.control.registry import assembly_register_controller

__all__ = ["FeedForwardPI"]


# combine temperature compensation with PiLock and write tx.heater.
# telemetry adds ff_codes, ff_active, and sensor_k.
# sensor_k reports measured sensor temperature minus the lock reference, in K.
# the control update can instead use a predicted temperature.
# integrator_saturated marks the applied code u+ff at a DAC rail.
# recorded model behavior — the interim site's 1.5% long-range floor gives about 84 K/W from the nearby heater cycle.
# about 0.26 W at its peak moves the die sensor roughly 20 K, about a quarter of the victim ring rise.
# recorded values were +22.9 K after the hot cusp and +19.6 K when nearby heater cycle starts at minimum.
# feedforward then removes about 3000–4300 heater codes on rings 1–7, with PI correcting the rest.
# ring zero still runs out of heater authority at the hot cusp.
# see controller_scorecard.md.
# nominal dlambda/dT at 25 degC underestimates hotter-ring tuning by about 15%, and the cold heater law also approximates the operating gain.
# ff_scale trims it.
# self-heating softens both base-temperature and heater effects, so their gain ratio does not require a separate relief factor.
# die-wide ramp tests found roughly +/-10–20% changes to residual errors already below 1 pm.
@assembly_register_controller("feedforward_pi")
class FeedForwardPI(PiLock):
    name = "feedforward_pi"

    @dataclass
    class Params(PiLock.Params):
        sensor: str | None = None          # temperature sensor name (temp.<name>) - None = the first one
        ff_codes_per_k: float | None = None  # calibrated K_ff at ff_ref_code (codes/K) - None - from nominal knowledge
        ff_ref_code: float | None = None   # code at which ff_codes_per_k holds (None - the lock code)
        ff_scale: float = 1.0              # multiplies K_ff (e.g. 1/relief if known - 1 = open-loop dlambda/dT)
        predict: str = "interpolate"       # hold | interpolate (first-order hold between deliveries, one period more lag, no steps) | extrapolate (filtered slope over the latency)
        slope_tau_s: float = 2e-3          # filter of the sensor slope (s)

    # choose the temperature sensor, decide whether feedforward is available, and allocate its prediction and reference state.
    def reset(
        self: FeedForwardPI,  # self = controller (mixed units) - temperature compensation and heater feedback state - type FeedForwardPI
        spec: ControllerSpec,  # spec = spec (mixed units) - controller channel layout, sensor names and allowed actuator ranges - type ControllerSpec
    ) -> None:  # return = None - stores the PI and feedforward state on self, or raises for an unusable sensor or mode - type None
        super().reset(spec)
        params = self.params
        # feedforward needs a temperature sensor in the spec.
        if not spec.temp_sensors:
            raise ValueError(f"{self.name}: the spec declares no temperature sensor")
        # a configured sensor name selects that sensor, otherwise the first declared sensor is used.
        sensor = spec.temp_sensors[0] if params.sensor is None else next(
            (t for t in spec.temp_sensors if t.name == params.sensor), None)
        # a configured name must match a declared sensor.
        if sensor is None:
            raise ValueError(f"{self.name}: no temperature sensor named {params.sensor!r}")
        # the sensor's channel must be visible to the controller.
        if sensor.channel not in spec.channels:
            raise ValueError(f"{self.name}: sensor channel {sensor.channel} is not exposed to the controller")
        self.ts = sensor
        nominal = self.nominal
        self.k_nominal = None
        # without a calibrated gain, nominal dlambda/dT supplies the feedforward gain when granted.
        if params.ff_codes_per_k is None and nominal.dlambda_dt_pm_per_k is not None:
            self.k_nominal = nominal.dlambda_dt_pm_per_k          # pm/K - divided by pm/code at run time
        # any code works here - this only asks whether physics_tuning_pm_per_code is available (it needs the heater_law and heater_efficiency tokens)
        self.ff_active = (params.ff_codes_per_k is not None) or (self.k_nominal is not None and
                                                            nominal.physics_tuning_pm_per_code(30000.0) is not None)
        sensor_shape = (spec.n_batch, 1)                         # one die sensor per world
        self.t_ref = np.full((spec.n_batch, spec.n_rings), np.nan)
        # per-world prediction state - latest and previous readings, filtered slope and delivery timing.
        self.t_last = np.full(sensor_shape, np.nan)
        self.t_meas = np.full(sensor_shape, np.nan)
        self.slope = np.zeros(sensor_shape)
        self.tick_last = np.full(sensor_shape, -1, np.int64)
        self.t_prev = np.full(sensor_shape, np.nan)
        self.dt_prev = np.zeros(sensor_shape)
        # refuse an unknown temperature prediction mode.
        if params.predict not in ("hold", "interpolate", "extrapolate"):
            raise ValueError(f"{self.name}: predict must be hold | interpolate | extrapolate, got {params.predict!r}")
        self.ff = np.zeros((spec.n_batch, spec.n_rings))
        self.k_ref_code = np.full((spec.n_batch, spec.n_rings), np.nan)
        self.was_locked = np.zeros((spec.n_batch, spec.n_rings), bool)
        # extrapolation horizon in seconds - sensor latency plus half a sample period.
        self.horizon_s = (sensor.latency_ticks + 0.5 * sensor.period_ticks) * spec.tick_s
        # the law _physics_feedforward_sensitivity schedules - 1/code (quadratic) for the calibrated constant, the nominal law otherwise
        self.ff_quadratic = params.ff_codes_per_k is not None or nominal.law != "power"

    # return feedforward sensitivity in heater codes per K at the supplied codes.
    # schedule a calibrated gain as reference_code/code for quadratic tuning.
    # otherwise divide nominal pm/K by nominal pm/code.
    # ff_scale is a gain-trim hyperparameter.
    # floor codes at one.
    # axes - B = worlds, N = rings.
    def _physics_feedforward_sensitivity(
        self: FeedForwardPI,  # self = controller (mixed units) - temperature compensation and heater feedback state - type FeedForwardPI
        code: np.ndarray,  # code = c (codes) - heater codes at which the gain is evaluated - type float64 ndarray, shape (B, N)
    ) -> np.ndarray:  # return = K_ff (codes/K) - feedforward sensitivity at each code - type float64 ndarray, shape (B, N)
        params = self.params
        # floor the gain code at one code.
        gain_code = np.maximum(code, 1.0)
        # a calibrated gain is scheduled as reference_code/code for quadratic tuning.
        if params.ff_codes_per_k is not None:
            # the reference code is ff_ref_code when set, otherwise the first lock code, otherwise the current code.
            reference_code = params.ff_ref_code if params.ff_ref_code is not None else np.where(np.isfinite(self.k_ref_code),
                                                                           self.k_ref_code, gain_code)
            # K_ff(code) = ff_scale*ff_codes_per_k*reference_code/code.
            return params.ff_scale * params.ff_codes_per_k * reference_code / gain_code
        tuning_pm_per_code = self.nominal.physics_tuning_pm_per_code(gain_code)
        # K_ff = ff_scale*(nominal pm/K)/(nominal pm/code), with the tuning floored at 1e-9 pm/code.
        return params.ff_scale * self.k_nominal / np.maximum(tuning_pm_per_code, 1e-9)

    # convert a die-temperature change dT in K to a bounded heater-code correction from PI state u.
    # for quadratic tuning, code*K_ff(code) is constant.
    # solve c^2=u^2-2*u*K_ff(u)*dT, then ff=c-u.
    # for linear power tuning, ff=-K_ff*dT.
    # keep u+ff inside the DAC range.
    # evaluate gain from u, not the already corrected u+ff.
    # feeding the correction into its own 1/code gain caused earlier large negative runaway.
    # recorded nearby heater cycle failures reached -7e3 codes at 55 ms and -8e7 at 58 ms on ring zero, then zero heater/FAULT.
    # taking feedforward into state on LOCK exit also prevents stale corrections from disrupting recovery.
    # axes - B = worlds, N = rings.
    def _physics_feedforward_codes(
        self: FeedForwardPI,  # self = controller (mixed units) - temperature compensation and heater feedback state - type FeedForwardPI
        u: np.ndarray,  # u = u (codes) - PI heater-code state - type float64 ndarray, shape (B, N)
        dT: np.ndarray,  # dT = dT (K) - predicted die-temperature change since each ring's lock reference - type float64 ndarray, shape (B, N)
    ) -> np.ndarray:  # return = ff (codes) - heater-code correction that keeps u + ff inside the DAC range - type float64 ndarray, shape (B, N)
        # quadratic tuning keeps code*K_ff(code) constant.
        if self.ff_quadratic:
            # floor the gain code at one code.
            gain_code = np.maximum(u, 1.0)
            # ff = c - u with c = sqrt(max(u^2 - 2*u*K_ff(u)*dT, 0)).
            ff = np.sqrt(np.maximum(u * u - 2.0 * gain_code * self._physics_feedforward_sensitivity(gain_code) * dT, 0.0)) - u
        else:
            # linear power tuning - ff = -K_ff*dT.
            ff = -self._physics_feedforward_sensitivity(u) * dT
        # keep u + ff inside [code_lo, code_hi].
        return np.clip(ff, self.code_lo - u, self.code_hi - u)

    # the integrator range in which u + ff (`_physics_feedforward_codes`) stays inside [code_lo, code_hi].
    # axes - B = worlds, N = rings.
    def _helper_integrator_limits(
        self: FeedForwardPI,  # self = controller (mixed units) - temperature compensation and heater feedback state - type FeedForwardPI
        u: np.ndarray,  # u = u (codes) - PI heater-code state - type float64 ndarray, shape (B, N)
        dT: np.ndarray,  # dT = dT (K) - predicted die-temperature change since each ring's lock reference - type float64 ndarray, shape (B, N)
    ) -> tuple[
        np.ndarray,  # return[0] = u_lo (codes) - lowest u whose corrected code stays at or above code_lo - type float64 ndarray, shape (B, N)
        np.ndarray,  # return[1] = u_hi (codes) - highest u whose corrected code stays at or below code_hi - type float64 ndarray, shape (B, N)
    ]:
        lo, hi = self.code_lo, self.code_hi
        # under the quadratic law c^2 = u^2 - b, so lo <= c <= hi bounds u^2 between lo^2 + b and hi^2 + b.
        if self.ff_quadratic:
            # b = 2*c*K_ff(c)*dT at the floored code c = max(u, 1).
            c = np.maximum(u, 1.0)
            b = 2.0 * c * self._physics_feedforward_sensitivity(c) * dT
            # u between these roots keeps the corrected code inside the DAC range.
            return (
                np.sqrt(np.maximum(lo * lo + b, 0.0)),
                np.sqrt(np.maximum(hi * hi + b, 0.0)),
            )
        # under the linear law ff = -k with k = K_ff*dT, so both bounds on u shift by k.
        k = self._physics_feedforward_sensitivity(u) * dT
        return (
            lo + k,
            hi + k,
        )

    # update the PI state, predict temperature, then add feedforward to applied heater code.
    # convert temperature code to Celsius.
    # temperature differences still use K.
    # update slope only on new finite samples, with filter time constant slope_tau_s.
    # hold uses the latest measurement.
    # interpolate ramps between consecutive readings over one delivery period.
    # extrapolate adds filtered slope times sensor latency, half a sample period, and elapsed time.
    # 'hold' uses the latest measurement.
    # 'interpolate' ramps from the previous to the latest reading over one delivery period.
    # 'extrapolate' adds filtered slope times sensor latency, half a sample period, and elapsed time since delivery.
    # interpolation avoids staircase command jumps at the cost of lag.
    # on entry to LOCK, set each ring's temperature reference and initial calibration reference code.
    # on exit, transfer its existing ff into u and the recovery guard, then clear ff.
    # bound PI state so the corrected output stays inside DAC rails.
    # stop type-two velocity from pushing farther into a rail.
    # finally compute ff from u and temperature change.
    # PI keeps correcting residual monitor error through u, preserving its gain schedule under quadratic tuning.
    # axes - B = worlds, N = rings.
    def step(
        self: FeedForwardPI,  # self = controller (mixed units) - temperature compensation and heater feedback state - type FeedForwardPI
        obs: Observation,  # obs = sample (mixed units) - released sensor readings, validity flags and applied settings at the controller edge - type Observation
    ) -> dict[str, np.ndarray]:  # return = commands (codes) - applied heater code u + ff under tx.heater - type dict[str, np.ndarray] holding an int64 ndarray, shape (B, N)
        spec = self._validation_reset_spec()
        params = self.params
        # sensor reading (held between deliveries - the new flag marks a delivery)
        code = np.asarray(obs.sensors[self.ts.channel], dtype=float).reshape(spec.n_batch, -1)[:, :1]
        new = np.asarray(obs.new[self.ts.channel], dtype=bool).reshape(spec.n_batch, -1)[:, :1]
        sensor_temp_c = self.ts.offset_c + self.ts.lsb_k * code
        new_finite = new & np.isfinite(sensor_temp_c)
        # update the readings, delivery timing and slope only on new finite samples.
        if new_finite.any():
            # the previous reading for interpolation is the last measurement, or this one at the first delivery.
            self.t_prev = np.where(new_finite & np.isfinite(self.t_meas), self.t_meas, np.where(new_finite,
                sensor_temp_c, self.t_prev))
            self.dt_prev = np.where(new_finite & (self.tick_last >= 0), (obs.tick - self.tick_last) * spec.tick_s,
                                    self.dt_prev)
            # first-order slope filter with time constant slope_tau_s and weight dt/(slope_tau_s + dt).
            dt = (obs.tick - self.tick_last) * spec.tick_s
            have = new_finite & (self.tick_last >= 0) & (dt > 0)
            raw_slope_k_per_s = np.where(have, (sensor_temp_c - self.t_meas) / np.where(dt > 0, dt, 1.0), 0.0)
            filter_weight = np.where(have, dt / (params.slope_tau_s + dt), 0.0)
            self.slope = np.where(have, self.slope + filter_weight * (raw_slope_k_per_s - self.slope), self.slope)
            # record this delivery as the latest measurement and its tick.
            self.t_meas = np.where(new_finite, sensor_temp_c, self.t_meas)
            self.tick_last = np.where(new_finite, obs.tick, self.tick_last)
        # the PI part (on the integrator u - the feed-forward is added to the output below)
        out = super().step(obs)["tx.heater"].astype(float)
        state = self.helper_ring_values("st")
        locked = (state == ST_LOCK)
        if self.ff_active:
            # a ring that left LOCK (a fall - RECAPTURE) takes its feed-forward into the integrator, bumpless (its recapture and fault codes are then applied codes), and takes a new reference at its next lock
            for b, n in zip(*np.nonzero(self.was_locked & ~locked)):
                ring_state = self.rings[b][n]
                ring_state.u += self.ff[b, n]
                ring_state.u_guard += self.ff[b, n]
            self.t_ref = np.where(locked, self.t_ref, np.nan)
            self.ff = np.where(locked, self.ff, 0.0)
        self.was_locked = locked
        u = self.helper_ring_values("u")
        if self.ff_active:
            # predict to now - latency + half a period + the time since the delivery (a ramp between deliveries, not a staircase of 1 kHz steps that the PI would see as disturbance steps)
            since_delivery_s = np.where(self.tick_last >= 0, (obs.tick - self.tick_last) * spec.tick_s, 0.0)
            # the configured prediction mode selects the temperature estimate t_hat.
            if params.predict == "extrapolate":
                # extrapolate - t_hat = t_meas + slope*(horizon + time since delivery).
                t_hat = self.t_meas + self.slope * (self.horizon_s + since_delivery_s)
            # interpolate - ramp from the previous to the latest reading over one delivery period.
            elif params.predict == "interpolate":
                # elapsed fraction of the last delivery interval, clipped to [0, 1].
                interpolation_fraction = np.clip(since_delivery_s / np.where(self.dt_prev > 0, self.dt_prev,
                    np.inf), 0.0, 1.0)
                t_hat = np.where(np.isfinite(self.t_prev),
                    self.t_prev + (self.t_meas - self.t_prev) * interpolation_fraction,
                                 self.t_meas)
            else:
                # hold - use the latest measurement.
                t_hat = self.t_meas
            entered_lock = locked & np.isnan(self.t_ref) & np.isfinite(self.t_meas)        # per ring, at each lock
            self.t_ref = np.where(entered_lock, t_hat, self.t_ref)
            self.k_ref_code = np.where(entered_lock & np.isnan(self.k_ref_code), u, self.k_ref_code)   # the first lock
            dT = np.where(np.isfinite(self.t_ref), t_hat - self.t_ref, 0.0)
            # anti-windup at the applied code's rails, as the PI's own clamp of u (its type-2 velocity stops there)
            u_lo, u_hi = self._helper_integrator_limits(u, dT)
            # hold u of each locked ring whose corrected code would pass a rail.
            for b, n in zip(*np.nonzero(locked & ((u < u_lo) | (u > u_hi)))):
                ring_state = self.rings[b][n]
                # below the lower limit, hold u there and stop negative type-2 velocity.
                if ring_state.u < u_lo[b, n]:
                    ring_state.u = float(u_lo[b, n])
                    ring_state.v = max(ring_state.v, 0.0)
                else:
                    # above the upper limit, hold u there and stop positive type-2 velocity.
                    ring_state.u = float(u_hi[b, n])
                    ring_state.v = min(ring_state.v, 0.0)
                u[b, n] = ring_state.u
            self.ff = np.where(locked, self._physics_feedforward_codes(u, dT), 0.0)
            # the PI keeps the integrator - the feed-forward shifts the applied code (bumpless - ff starts at 0)
            out = np.clip(np.rint(u + self.ff), self.code_lo, self.code_hi)
            # the PI integrator u keeps closing the loop on the monitor (it integrates the residual) - its gain schedule u_ref / u stays exact - with the quadratic law the tuning goes as c^2 = u^2 - const dT
        return {"tx.heater": out.astype(np.int64)}

    # add ff_codes, ff_active and sensor_k to the PiLock telemetry, judging saturation on the applied code.
    # axes - B = worlds, N = rings.
    def telemetry(
        self: FeedForwardPI,  # self = controller (mixed units) - temperature compensation and heater feedback state - type FeedForwardPI
    ) -> dict[str, np.ndarray]:  # return = telemetry (mixed units) - PiLock arrays plus ff_codes, sensor_k and ff_active - type dict[str, np.ndarray], each shape (B, N)
        telemetry = super().telemetry()
        shape = telemetry["state"].shape
        # sensor_k is the measured temperature minus each ring's lock reference in K, NaN before a lock.
        dT =np.broadcast_to(np.where(np.isfinite(self.t_ref), self.t_meas - self.t_ref, np.nan), shape)
        telemetry.update(ff_codes=self.ff.copy(), sensor_k=np.array(dT, dtype=float),
                 ff_active=np.full(shape, float(self.ff_active)))
        if self.ff_active:              # the clamp is on the applied code u + ff (where the anti-windup holds u)
            applied_codes = np.rint(telemetry["integrator"] + self.ff)
            telemetry["integrator_saturated"] = (telemetry["state"] == ST_LOCK) & ((applied_codes <= self.code_lo) | (applied_codes >= self.code_hi))
        return telemetry
