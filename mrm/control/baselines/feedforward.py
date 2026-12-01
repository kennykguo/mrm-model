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
# g26 assumes a die sensor about 1 mm from the bank, at 1 kHz with 1 ms latency and 0.0625 K/code.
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
# recorded model behavior — the interim site's 1.5% long-range floor gives about 84 K/W from the A1 aggressor.
# about 0.26 W at its peak moves the die sensor roughly 20 K, about a quarter of the victim ring rise.
# recorded values were +22.9 K after the hot cusp and +19.6 K when A1 starts at minimum.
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

    def reset(
        self: FeedForwardPI,  # self = controller (mixed units) - temperature compensation and heater feedback state - type FeedForwardPI
        spec: ControllerSpec,  # spec = spec (mixed units) - controller channel layout, sensor names and allowed actuator ranges - type ControllerSpec
    ) -> None:
        super().reset(spec)
        params = self.params
        if not spec.temp_sensors:
            raise ValueError(f"{self.name}: the spec declares no temperature sensor")
        sensor = spec.temp_sensors[0] if params.sensor is None else next(
            (t for t in spec.temp_sensors if t.name == params.sensor), None)
        if sensor is None:
            raise ValueError(f"{self.name}: no temperature sensor named {params.sensor!r}")
        if sensor.channel not in spec.channels:
            raise ValueError(f"{self.name}: sensor channel {sensor.channel} is not exposed to the controller")
        self.ts = sensor
        nominal = self.nominal
        self.k_nominal = None
        if params.ff_codes_per_k is None and nominal.dlambda_dt_pm_per_k is not None:
            self.k_nominal = nominal.dlambda_dt_pm_per_k          # pm/K - divided by pm/code at run time
        # any code works here - this only asks whether physics_tuning_pm_per_code is available (it needs the heater_law and heater_efficiency tokens)
        self.ff_active = (params.ff_codes_per_k is not None) or (self.k_nominal is not None and
                                                            nominal.physics_tuning_pm_per_code(30000.0) is not None)
        sensor_shape = (spec.n_batch, 1)                         # one die sensor per world
        self.t_ref = np.full((spec.n_batch, spec.n_rings), np.nan)
        self.t_last = np.full(sensor_shape, np.nan)
        self.t_meas = np.full(sensor_shape, np.nan)
        self.slope = np.zeros(sensor_shape)
        self.tick_last = np.full(sensor_shape, -1, np.int64)
        self.t_prev = np.full(sensor_shape, np.nan)
        self.dt_prev = np.zeros(sensor_shape)
        if params.predict not in ("hold", "interpolate", "extrapolate"):
            raise ValueError(f"{self.name}: predict must be hold | interpolate | extrapolate, got {params.predict!r}")
        self.ff = np.zeros((spec.n_batch, spec.n_rings))
        self.k_ref_code = np.full((spec.n_batch, spec.n_rings), np.nan)
        self.was_locked = np.zeros((spec.n_batch, spec.n_rings), bool)
        self.horizon_s = (sensor.latency_ticks + 0.5 * sensor.period_ticks) * spec.tick_s
        # the law _physics_feedforward_sensitivity schedules - 1/code (quadratic) for the calibrated constant, the nominal law otherwise
        self.ff_quadratic = params.ff_codes_per_k is not None or nominal.law != "power"

    # return feedforward sensitivity in heater codes per K at the supplied codes.
    # schedule a calibrated gain as reference_code/code for quadratic tuning.
    # otherwise divide nominal pm/K by nominal pm/code.
    # ff_scale is a gain-trim hyperparameter.
    # floor codes at one.
    def _physics_feedforward_sensitivity(
        self: FeedForwardPI,  # self = controller (mixed units) - temperature compensation and heater feedback state - type FeedForwardPI
        code: np.ndarray,
    ) -> np.ndarray:
        params = self.params
        gain_code = np.maximum(code, 1.0)
        if params.ff_codes_per_k is not None:
            reference_code = params.ff_ref_code if params.ff_ref_code is not None else np.where(np.isfinite(self.k_ref_code),
                                                                           self.k_ref_code, gain_code)
            return params.ff_scale * params.ff_codes_per_k * reference_code / gain_code
        tuning_pm_per_code = self.nominal.physics_tuning_pm_per_code(gain_code)
        return params.ff_scale * self.k_nominal / np.maximum(tuning_pm_per_code, 1e-9)

    # convert a die-temperature change dT in K to a bounded heater-code correction from PI state u.
    # for quadratic tuning, code*K_ff(code) is constant.
    # solve c^2=u^2-2*u*K_ff(u)*dT, then ff=c-u.
    # for linear power tuning, ff=-K_ff*dT.
    # keep u+ff inside the DAC range.
    # evaluate gain from u, not the already corrected u+ff.
    # feeding the correction into its own 1/code gain caused earlier large negative runaway.
    # recorded A1 failures reached -7e3 codes at 55 ms and -8e7 at 58 ms on ring zero, then zero heater/FAULT.
    # taking feedforward into state on LOCK exit also prevents stale corrections from disrupting recovery.
    def _physics_feedforward_codes(
        self: FeedForwardPI,  # self = controller (mixed units) - temperature compensation and heater feedback state - type FeedForwardPI
        u: np.ndarray,
        dT: np.ndarray,
    ) -> np.ndarray:
        if self.ff_quadratic:
            gain_code = np.maximum(u, 1.0)
            ff = np.sqrt(np.maximum(u * u - 2.0 * gain_code * self._physics_feedforward_sensitivity(gain_code) * dT, 0.0)) - u
        else:
            ff = -self._physics_feedforward_sensitivity(u) * dT
        return np.clip(ff, self.code_lo - u, self.code_hi - u)

    # the integrator range in which u + ff (`_physics_feedforward_codes`) stays inside [code_lo, code_hi].
    def _helper_integrator_limits(
        self: FeedForwardPI,  # self = controller (mixed units) - temperature compensation and heater feedback state - type FeedForwardPI
        u: np.ndarray,
        dT: np.ndarray,
    ) -> tuple[
        np.ndarray,
        np.ndarray,
    ]:
        lo, hi = self.code_lo, self.code_hi
        if self.ff_quadratic:
            c = np.maximum(u, 1.0)
            b = 2.0 * c * self._physics_feedforward_sensitivity(c) * dT
            return (
                np.sqrt(np.maximum(lo * lo + b, 0.0)),
                np.sqrt(np.maximum(hi * hi + b, 0.0)),
            )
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
    def step(
        self: FeedForwardPI,  # self = controller (mixed units) - temperature compensation and heater feedback state - type FeedForwardPI
        obs: Observation,
    ) -> dict[str, np.ndarray]:
        spec = self._validation_reset_spec()
        params = self.params
        # sensor reading (held between deliveries - the new flag marks a delivery)
        code = np.asarray(obs.sensors[self.ts.channel], dtype=float).reshape(spec.n_batch, -1)[:, :1]
        new = np.asarray(obs.new[self.ts.channel], dtype=bool).reshape(spec.n_batch, -1)[:, :1]
        sensor_temp_c = self.ts.offset_c + self.ts.lsb_k * code
        new_finite = new & np.isfinite(sensor_temp_c)
        if new_finite.any():
            self.t_prev = np.where(new_finite & np.isfinite(self.t_meas), self.t_meas, np.where(new_finite,
                sensor_temp_c, self.t_prev))
            self.dt_prev = np.where(new_finite & (self.tick_last >= 0), (obs.tick - self.tick_last) * spec.tick_s,
                                    self.dt_prev)
            dt = (obs.tick - self.tick_last) * spec.tick_s
            have = new_finite & (self.tick_last >= 0) & (dt > 0)
            raw_slope_k_per_s = np.where(have, (sensor_temp_c - self.t_meas) / np.where(dt > 0, dt, 1.0), 0.0)
            filter_weight = np.where(have, dt / (params.slope_tau_s + dt), 0.0)
            self.slope = np.where(have, self.slope + filter_weight * (raw_slope_k_per_s - self.slope), self.slope)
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
            if params.predict == "extrapolate":
                t_hat = self.t_meas + self.slope * (self.horizon_s + since_delivery_s)
            elif params.predict == "interpolate":
                interpolation_fraction = np.clip(since_delivery_s / np.where(self.dt_prev > 0, self.dt_prev,
                    np.inf), 0.0, 1.0)
                t_hat = np.where(np.isfinite(self.t_prev),
                    self.t_prev + (self.t_meas - self.t_prev) * interpolation_fraction,
                                 self.t_meas)
            else:
                t_hat = self.t_meas
            entered_lock = locked & np.isnan(self.t_ref) & np.isfinite(self.t_meas)        # per ring, at each lock
            self.t_ref = np.where(entered_lock, t_hat, self.t_ref)
            self.k_ref_code = np.where(entered_lock & np.isnan(self.k_ref_code), u, self.k_ref_code)   # the first lock
            dT = np.where(np.isfinite(self.t_ref), t_hat - self.t_ref, 0.0)
            # anti-windup at the applied code's rails, as the PI's own clamp of u (its type-2 velocity stops there)
            u_lo, u_hi = self._helper_integrator_limits(u, dT)
            for b, n in zip(*np.nonzero(locked & ((u < u_lo) | (u > u_hi)))):
                ring_state = self.rings[b][n]
                if ring_state.u < u_lo[b, n]:
                    ring_state.u = float(u_lo[b, n])
                    ring_state.v = max(ring_state.v, 0.0)
                else:
                    ring_state.u = float(u_hi[b, n])
                    ring_state.v = min(ring_state.v, 0.0)
                u[b, n] = ring_state.u
            self.ff = np.where(locked, self._physics_feedforward_codes(u, dT), 0.0)
            # the PI keeps the integrator - the feed-forward shifts the applied code (bumpless - ff starts at 0)
            out = np.clip(np.rint(u + self.ff), self.code_lo, self.code_hi)
            # the PI integrator u keeps closing the loop on the monitor (it integrates the residual) - its gain schedule u_ref / u stays exact - with the quadratic law the tuning goes as c^2 = u^2 - const dT
        return {"tx.heater": out.astype(np.int64)}

    def telemetry(
        self: FeedForwardPI,  # self = controller (mixed units) - temperature compensation and heater feedback state - type FeedForwardPI
    ) -> dict[str, np.ndarray]:
        telemetry = super().telemetry()
        shape = telemetry["state"].shape
        dT = np.broadcast_to(np.where(np.isfinite(self.t_ref), self.t_meas - self.t_ref, np.nan), shape)
        telemetry.update(ff_codes=self.ff.copy(), sensor_k=np.array(dT, dtype=float),
                 ff_active=np.full(shape, float(self.ff_active)))
        if self.ff_active:              # the clamp is on the applied code u + ff (where the anti-windup holds u)
            applied_codes = np.rint(telemetry["integrator"] + self.ff)
            telemetry["integrator_saturated"] = (telemetry["state"] == ST_LOCK) & ((applied_codes <= self.code_lo) | (applied_codes >= self.code_hi))
        return telemetry
