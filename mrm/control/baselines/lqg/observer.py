# Advance the Kalman observer and controller at a sensor update.
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np

from mrm.control import models as linear_models
from mrm.control.api import BaseController, ControllerSpec, Observation
from mrm.control.baselines.lqg.acquisition import (
    Acquisition,
    _helper_acquisition_step,
    _helper_monitor_measurement,
)
from mrm.control.baselines.lqg.design import (
    ST_INIT,
    ST_LOCK,
    ST_PROBE,
    ST_RAMP,
    ST_RELOCK,
    LqgDesign,
    assembly_lqg_design,
)
from mrm.control.registry import assembly_register_controller


# run nominal-model estimation and heater regulation with optional one-time acquisition.
# use the mean or latest released monitor code.
# after a peak probe, normalize net monitor amplitude by nominal_peak/measured_peak.
# regulation still holds a monitor setpoint after calibration.
# laser power, gain, and dark-current changes can move its corresponding detuning.
# nominal lightmatter_2026_eight_ring_transmitter target is about 0.77 of net peak.
# a later power drop above -10*log10(0.77), about 1.1 dB, can put the target above the reachable peak and drive a fold crossing.
# LOCK has no loss detector or reacquisition.
# locked telemetry tests estimated error against lock_pm - it does not measure true detuning.
# see controllers_c.md for recorded limits.
# state telemetry is init/ramp/probe/relock/lock/fail.
# integrator reports disturbance estimate in pm.
# innovation_codes is the measurement residual.
# target and noise scales are design choices.
@assembly_register_controller("kalman_lqg")
class KalmanLQG(BaseController):
    name = "kalman_lqg"

    @dataclass
    class Params:
        target: str = "oma_opt"              # oma_opt | detuning | frac_of_peak (nominal model)
        target_detuning_pm: float | None = None   # target = detuning - the detuning to hold, pm
        target_frac: float = 0.75            # target = frac_of_peak - the fraction of the nominal drop peak
        latency_ticks: int = 1               # digital pipeline depth, ticks (the command latches this late)
        measurement: str = "mean"            # mean | latest
        q_pm: float = 1.0                    # LQR - detuning error scale, pm
        r_codes: float = 40.0                # LQR - heater move scale, codes
        q_d_pm: float = 0.3                  # Kalman - random walk of the disturbance d, pm per step
        q_rate_pm_per_ms: float = 2.0        # Kalman - random walk of its rate r, pm/ms per step
        q_x_pm: float = 0.01                 # Kalman - thermal-state model error per step, as the detuning it causes, pm
        sigma_extra_codes: float = 2.0       # unmodelled measurement error, added in quadrature to the AFE noise
        ramp: bool = True                    # model the rate state r (type 2) - False - d only
        lock_pm: float = 5.0                 # telemetry - declared lock when |estimated error| < lock_pm
        start: str = "warm"                  # warm | cold
        probe_peak: bool = False             # warm start - measure the drop peak before locking
        ramp_step: float = 40.0              # cold start - ramp step, heater codes per controller step (Acquisition)
        ramp_margin_codes: float | None = None    # None - 1.5 x the nominal hysteresis + 1000 codes
        probe_step: float = 10.0
        probe_fine_step: float = 2.0
        relock_step: float = 40.0
        relock_guard_codes: float | None = None   # None - half the nominal hysteresis
        fold_frac: float = 0.6

    # resolve the settings and expose the declared pipeline latency before reset.
    def __init__(
        self: KalmanLQG,  # self = controller (mixed units) - estimated plant state and heater regulation for the bank - type KalmanLQG
        params: Mapping[str, Any] | KalmanLQG.Params | None = None,  # params = params (mixed units) - setting values or a Params instance, or None for defaults - type mapping, KalmanLQG.Params or None
        **kw: Any,  # kw = overrides (mixed units) - individual Params fields that replace those in params - type dict of keyword values
    ) -> None:  # return = None - stores the settings and latency_ticks on self - type None
        super().__init__(params, **kw)
        self.latency_ticks = int(self.params.latency_ticks)

    # -- design (shared with the MPC and the compiled version)
    # select the nominal operating point named by Params.target.
    def _assembly_operating_point(
        self: KalmanLQG,  # self = controller (mixed units) - estimated plant state and heater regulation for the bank - type KalmanLQG
    ) -> linear_models.OperatingPoint:  # return = operating_point (mixed units) - target at which the nominal model is linearized - type OperatingPoint
        p = self.params
        # oma_opt uses the default operating point.
        if p.target == "oma_opt":
            return linear_models.OperatingPoint()
        # detuning holds target_detuning_pm, which must be set.
        if p.target == "detuning":
            # a detuning target without its value cannot be linearized.
            if p.target_detuning_pm is None:
                raise ValueError("target = detuning needs target_detuning_pm")
            # convert the target detuning from pm to m.
            return linear_models.OperatingPoint(detuning_m=p.target_detuning_pm * 1e-12)
        # frac_of_peak holds target_frac of the nominal drop peak.
        if p.target == "frac_of_peak":
            return linear_models.OperatingPoint(detuning_frac_of_peak=p.target_frac)
        raise ValueError(f"target {p.target!r}: oma_opt | detuning | frac_of_peak")

    # Linearize spec.nominal (only the nominal design, as the knowledge rules allow) and design the Kalman/LQR gains (deterministic in spec).
    def assembly_estimator_design(
        self: KalmanLQG,  # self = controller (mixed units) - estimated plant state and heater regulation for the bank - type KalmanLQG
        spec: ControllerSpec,  # spec = spec (mixed units) - controller channel layout, sensor names and allowed actuator ranges - type ControllerSpec
    ) -> LqgDesign:  # return = design (mixed units) - per-ring augmented model, Kalman gain and regulator gain - type LqgDesign
        params = self.params
        linear_models.validation_knowledge_tokens(spec.knowledge, who=self.name)
        # a model-based controller needs the nominal design.
        if spec.nominal is None:
            raise ValueError(f"{self.name}: ControllerSpec.nominal is None; a model-based controller needs it")
        if spec.schedule != "simultaneous":
            # round_robin applies one ring's command per edge - the model, the delay line and the gains assume every ring's command acts each period, so the predictor would run on commands that were never applied
            raise ValueError(f"{self.name}: controller_interface.schedule = {spec.schedule!r} is not supported "
                             f"(the design assumes a command for every ring at every edge: simultaneous)")
        models = linear_models.assembly_linear_bank_models(spec.nominal, self._assembly_operating_point(), spec.helper_period_s,
                                  latency_ticks=self.latency_ticks, measurement=params.measurement)
        # the nominal model must describe every ring of the spec.
        if len(models) != spec.n_rings:
            raise ValueError(f"nominal model has {len(models)} rings, the spec {spec.n_rings}")
        # a mean measurement averages period_ticks/adc period samples, at least one, and latest uses one sample.
        samples_per_update = max(1.0, spec.period_ticks / spec.adc.period_ticks) if params.measurement == "mean" else 1.0
        design = assembly_lqg_design(models, q_pm=params.q_pm, r_codes=params.r_codes, q_d_pm=params.q_d_pm,
                       q_rate_pm_per_ms=params.q_rate_pm_per_ms, q_x_pm=params.q_x_pm,
                           sigma_extra_codes=params.sigma_extra_codes,
                       samples_per_step=samples_per_update, ramp=params.ramp)
        # every ring needs a regulator, which requires heater authority at the nominal operating point.
        if not np.all(design.regulated):
            raise ValueError(f"{self.name}: the nominal design has no regulator for rings "
                             f"{np.flatnonzero(~design.regulated).tolist()} (no heater authority at the nominal operating "
                             f"point: code range, driver compliance or an open-loop-unstable target)")
        return design

    # copy the acquisition settings from Params.
    def _assembly_acquisition_settings(
        self: KalmanLQG,  # self = controller (mixed units) - estimated plant state and heater regulation for the bank - type KalmanLQG
    ) -> Acquisition:  # return = settings (mixed units) - acquisition start, steps, margins and fold fraction - type Acquisition
        p = self.params
        return Acquisition(start=p.start, probe_peak=p.probe_peak, ramp_step=p.ramp_step,
                           ramp_margin_codes=p.ramp_margin_codes, probe_step=p.probe_step,
                           probe_fine_step=p.probe_fine_step, relock_step=p.relock_step,
                           relock_guard_codes=p.relock_guard_codes, fold_frac=p.fold_frac)

    # check the modes, design the estimator, fill unset acquisition margins, and allocate per-ring state.
    def reset(
        self: KalmanLQG,  # self = controller (mixed units) - estimated plant state and heater regulation for the bank - type KalmanLQG
        spec: ControllerSpec,  # spec = spec (mixed units) - controller channel layout, sensor names and allowed actuator ranges - type ControllerSpec
    ) -> None:  # return = None - stores the design, acquisition settings and per-ring state on self - type None
        super().reset(spec)
        # refuse an unknown measurement mode.
        if self.params.measurement not in ("mean", "latest"):
            raise ValueError("measurement must be mean | latest")
        # refuse an unknown start mode.
        if self.params.start not in ("warm", "cold"):
            raise ValueError("start must be warm | cold")
        self.design = d = self.assembly_estimator_design(spec)
        self.acq = self._assembly_acquisition_settings()
        hyst = self.physics_hysteresis_codes(d)
        # unset margins default to a ramp margin of 1.5 x the largest hysteresis + 1000 codes and a guard of half the smallest.
        if self.acq.ramp_margin_codes is None or self.acq.relock_guard_codes is None:
            from dataclasses import replace
            # each unset margin takes its default, and a configured one is kept.
            self.acq = replace(self.acq,
                            ramp_margin_codes=(1.5 * float(np.max(hyst)) + 1000.0 if self.acq.ramp_margin_codes is None
                                               else self.acq.ramp_margin_codes),
                            relock_guard_codes=(0.5 * float(np.min(hyst)) if self.acq.relock_guard_codes is None
                                                else self.acq.relock_guard_codes))
        # per-ring estimate, applied command, state, acquisition memory and innovation.
        B, N = spec.n_batch, spec.n_rings
        self.z = np.zeros((B, N, d.helper_state_count))
        self.u = np.zeros((B, N))                 # applied command (codes, float)
        self.state = np.full((B, N), ST_INIT, np.int64)
        self.mem = {"ymax": np.zeros((B, N)), "ypk": np.tile(d.y_pk, (B, 1)), "seen": np.zeros((B, N), bool),
                    "y_prev": np.zeros((B, N)), "u_fold": np.full((B, N), -np.inf), "last_step": np.ones((B, N)),
                    "slope_max": np.zeros((B, N)), "probe_n": np.zeros((B, N), np.int64),
                    "u_end": np.tile(d.u0 + self.acq.ramp_margin_codes, (B, 1))}
        self.innov = np.zeros((B, N))
        # heater code range, and the first step reads the applied codes.
        self.code_min = float(spec.heater_dac.code_min)
        self.code_max = float(spec.heater_dac.code_max)
        self._started = False

    # nominal self-heating hysteresis of every ring in heater codes - the resonance shift G P_abs at the peak, s Z_opt P_abs,peak, over the open-loop (self-heating-free) detuning per code.
    # axes - N = rings.
    @staticmethod
    def physics_hysteresis_codes(
        d: LqgDesign,  # d = design (mixed units) - LQG design whose linear models carry the nominal operating point - type LqgDesign
    ) -> np.ndarray:  # return = hysteresis (codes) - nominal self-heating hysteresis of each ring - type float64 ndarray, shape (N,)
        out = []
        # one hysteresis per ring model, where n is the ring index of that model.
        for lm in d.models:
            sp, n = lm.op, lm.ring
            # absorbed power at the peak - P_abs scaled by the drop-power ratio of peak to operating point.
            p_pk = sp.p_abs_w[n] * sp.p_drop_peak_w[n] / sp.p_drop_w[n]
            # resonance shift at the peak, s * Z_opt * P_abs,peak.
            shift = sp.s_m_per_k[n] * sp.z_opt_k_per_w[n] * p_pk
            # open-loop (self-heating-free) detuning per heater code.
            per_code = lm.solver_static_gain()[1, 0] * lm.helper_selfheat_factor
            # hysteresis in heater codes is the shift over the detuning per code.
            out.append(shift / per_code)
        return np.array(out)

    # -- helpers
    # Measurement on the nominal scale (identity until a peak has been measured).
    # axes - B = worlds, N = rings.
    def _helper_nominal_scale_measurement(
        self: KalmanLQG,  # self = controller (mixed units) - estimated plant state and heater regulation for the bank - type KalmanLQG
        y: np.ndarray,  # y = y (ADC codes) - monitor measurement - type float64 ndarray, shape (B, N)
    ) -> np.ndarray:  # return = y_n (ADC codes) - measurement with its net part scaled to the nominal peak - type float64 ndarray, shape (B, N)
        d = self.design
        ypk = self.mem["ypk"]
        # scale the net reading by nominal_peak/measured_peak, with a one-code floor on the measured net peak.
        scale = (d.y_pk - d.y_zero)[None] / np.maximum(ypk - d.y_zero[None], 1.0)
        return np.where(ypk == d.y_pk[None], y, d.y_zero[None] + (y - d.y_zero[None]) * scale)

    # Steady state that explains the measurement at the applied command (warm hand-over).
    # axes - B = worlds, N = rings.
    def _solver_initial_filter_state(
        self: KalmanLQG,  # self = controller (mixed units) - estimated plant state and heater regulation for the bank - type KalmanLQG
        mask: np.ndarray,  # mask = m (1) - rings whose estimate restarts - type bool ndarray, shape (B, N)
        y_n: np.ndarray,  # y_n = y_n (ADC codes) - measurement on the nominal scale - type float64 ndarray, shape (B, N)
    ) -> None:  # return = None - writes the steady-state estimate z of the selected rings - type None
        design = self.design
        # du = u - u0, with monitor gains Cy*zu per code and Cy*zd per pm of disturbance.
        command_deviation = self.u - design.u0[None]
        monitor_gain_u = np.einsum("nz,nz->n", design.Cy, design.zu)[None]
        monitor_gain_d = np.einsum("nz,nz->n", design.Cy, design.zd)[None]
        # disturbance d in pm that explains the monitor deviation left after the command's share.
        disturbance_pm = (y_n - design.y0[None] - monitor_gain_u * command_deviation) / monitor_gain_d
        # steady state z = du*zu + d*zd.
        z = command_deviation[..., None] * design.zu[None] + disturbance_pm[..., None] * design.zd[None]
        self.z = np.where(mask[..., None], z, self.z)

    # Heater command (B, N) float codes from the posterior estimate (LQG - u0 - Kf z).
    # `lock` marks the rings in ST_LOCK (the others are ignored by the caller).
    # Subclasses (the MPC) replace this law.
    # axes - B = worlds, N = rings.
    def _helper_heater_command(
        self: KalmanLQG,  # self = controller (mixed units) - estimated plant state and heater regulation for the bank - type KalmanLQG
        lock: np.ndarray,  # lock = locked (1) - rings in ST_LOCK - type bool ndarray, shape (B, N)
    ) -> np.ndarray:  # return = u (codes) - unrounded heater command - type float64 ndarray, shape (B, N)
        d = self.design
        # u = u0 - Kf z.
        udev = -np.einsum("nz,bnz->bn", d.Kf, self.z)
        return d.u0[None] + udev

    # advance the estimate with the clipped issued command and the modelled delay states.
    # axes - B = worlds, N = rings.
    def _physics_advance_estimate(
        self: KalmanLQG,  # self = controller (mixed units) - estimated plant state and heater regulation for the bank - type KalmanLQG
        mask: np.ndarray,  # mask = m (1) - rings whose estimate is propagated - type bool ndarray, shape (B, N)
    ) -> None:  # return = None - advance the estimate with the clipped issued command and the modelled delay states - type None
        # d is the LQG design.
        d = self.design
        # command deviation u - u0 of the clipped issued command.
        udev = self.u - d.u0[None]
        # prediction zp+ = Phi z + Gz*(u - u0).
        zp = np.einsum("nij,bnj->bni", d.Phi, self.z) + udev[..., None] * d.Gz[None]
        self.z = np.where(mask[..., None], zp, self.z)

    # read monitor data, correct the estimate, choose a bounded command, then predict.
    # on warm handoff, initialize the steady state explaining the measurement at the current code.
    # for ST_LOCK, innovation is normalized measurement minus nominal output minus predicted deviation.
    # apply the Kalman correction only to valid samples.
    # control uses the posterior estimate.
    # round and clip requested heater codes before prediction.
    # delayed states carry them to their modelled actuation time.
    # acquisition states instead run _helper_acquisition_step and initialize the filter at handoff.
    # retain this measurement/control/prediction order.
    # axes - B = worlds, N = rings.
    def step(
        self: KalmanLQG,  # self = controller (mixed units) - estimated plant state and heater regulation for the bank - type KalmanLQG
        obs: Observation,  # obs = sample (mixed units) - released sensor readings, validity flags and applied settings at the controller edge - type Observation
    ) -> dict[str, np.ndarray]:  # return = commands (codes) - heater command for every world and ring under tx.heater - type dict[str, np.ndarray] holding an int64 ndarray, shape (B, N)
        spec = self._validation_reset_spec()
        design = self.design
        y, ok, _ = _helper_monitor_measurement(obs, self.params.measurement)
        if not self._started:                    # start from the latched registers (the applied codes)
            try:
                self.u = np.asarray(obs.sensors["tx.heater.applied"], float).copy()
            except KeyError:                         # not exposed - the nominal lock code (as the compiled step)
                self.u = np.rint(np.broadcast_to(design.u0[None], self.u.shape)).astype(float)
            self._started = True
        init = self.state == ST_INIT
        # rings still in INIT start at their first valid sample.
        if np.any(init & ok):
            # the starting rings are those in INIT with a valid sample.
            go = init & ok
            # a cold start ramps first.
            if self.acq.start == "cold":
                initial_state = ST_RAMP
            else:
                # a warm start probes the peak first only when probe_peak is set.
                initial_state = ST_PROBE if self.acq.probe_peak else ST_LOCK
            # a direct warm lock starts the filter from the steady state explaining this measurement.
            if initial_state == ST_LOCK:
                self._solver_initial_filter_state(go, self._helper_nominal_scale_measurement(y))
            self.state = np.where(go, initial_state, self.state)
            self.mem["ymax"][...] = np.where(go, 0.0, self.mem["ymax"])
        lock = self.state == ST_LOCK
        # 1-2 - Kalman update on the locked rings
        y_n = self._helper_nominal_scale_measurement(y)
        predicted_monitor = np.einsum("nz,bnz->bn", design.Cy, self.z)
        self.innov = np.where(lock & ok, y_n - design.y0[None] - predicted_monitor, 0.0)
        measurement_mask = lock & ok
        self.z = np.where(measurement_mask[..., None], self.z + self.innov[..., None] * design.Lk[None], self.z)
        # 3 - command
        # locked rings take the rounded LQG command clipped to the code range.
        u_new = self.u.copy()
        u_lqg = np.clip(np.rint(self._helper_heater_command(lock)), self.code_min, self.code_max)
        u_new = np.where(lock, u_lqg, u_new)
        acquiring = np.isin(self.state, (ST_RAMP, ST_PROBE, ST_RELOCK))
        # acquiring rings run the acquisition step instead of the regulator.
        if np.any(acquiring):
            # nominal monitor slope per heater code, Cy*zu.
            gyu = np.einsum("nz,nz->n", design.Cy, design.zu)[None]
            acquisition_state, acquisition_codes, handoff = _helper_acquisition_step(self.state, self.u, y, ok, self.mem,
                design.helper_target_fraction[None], design.y_zero[None],
                                     design.y_pk[None], design.sigma_y[None], gyu, self.acq, self.code_min,
                                         self.code_max)
            u_new = np.where(acquiring, np.rint(acquisition_codes), u_new)
            # rings handed over to LOCK start the filter from the steady state explaining this measurement.
            if np.any(handoff):
                self._solver_initial_filter_state(handoff, self._helper_nominal_scale_measurement(y))
            self.state = np.where(acquiring, acquisition_state, self.state)
        self.mem["y_prev"][...] = np.where(ok, y, self.mem["y_prev"])
        # 4 - predict with the applied command
        self.u = u_new
        self._physics_advance_estimate(self.state == ST_LOCK)
        return {"tx.heater": u_new.astype(np.int64)}

    # report state, lock, estimated detuning, disturbance, saturation, innovation and peak of every ring.
    # axes - B = worlds, N = rings.
    def telemetry(
        self: KalmanLQG,  # self = controller (mixed units) - estimated plant state and heater regulation for the bank - type KalmanLQG
    ) -> dict[str, np.ndarray]:  # return = telemetry (mixed units) - estimator and regulator arrays keyed by name - type dict[str, np.ndarray], each shape (B, N)
        design = self.design
        lock = self.state == ST_LOCK
        detuning_error_pm = np.einsum("nz,bnz->bn", design.Cd, self.z)          # pm deviation from the target
        return {"state": self.state.astype(float),
                "locked": (lock & (np.abs(detuning_error_pm) < self.params.lock_pm)).astype(float),
                "detuning_est_pm": np.where(lock, design.det0_pm[None] + detuning_error_pm, np.nan),
                "integrator": self.z[..., design.nc],
                "integrator_saturated": (lock & ((self.u <= self.code_min) | (self.u >= self.code_max))).astype(float),
                "innovation_codes": self.innov.copy(),
                "peak_codes": self.mem["ypk"].copy()}
