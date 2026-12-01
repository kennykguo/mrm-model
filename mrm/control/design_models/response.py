# Find the modulation target and linearize the delayed temperature and sensor response.
from __future__ import annotations

import math
from collections.abc import Iterator, Sequence
from numpy.typing import ArrayLike
from dataclasses import dataclass, field

import numpy as np
import scipy.linalg as sla

from mrm.control.design_models.equilibrium import (
    StaticPoint,
)


# average the age of usable monitor information at controller edges over a repeating ADC schedule.
def helper_measurement_age_ticks(
    period_ticks: int,  # period_ticks = controller period (plant ticks) - interval between controller edges - type int scalar
    adc_period_ticks: int,  # adc_period_ticks = sample period (plant ticks) - time between samples of this ring - type int scalar
    adc_latency_ticks: int,  # adc_latency_ticks = latency (plant ticks) - delay from sample completion to release - type int scalar
    window_ticks: int,  # window_ticks = integration window (plant ticks) - number of plant intervals averaged per sample - type int scalar
    *,
    adc_phase_ticks: int = 0,  # adc_phase_ticks = ADC phase (plant ticks) - offset of this ring's sample completion edges - type int scalar
    ctrl_phase_ticks: int = 0,  # ctrl_phase_ticks = controller phase (plant ticks) - offset of the controller update edges - type int scalar
    mode: str = "mean",  # mode = selection (1) - mean of all newly released samples or latest sample on each edge - type str
    afe_tau_ticks: float = 0.0,  # afe_tau_ticks = analog lag (plant ticks) - effective signal age added by the RC front end - type float scalar
) -> float:  # return = average age (plant ticks) - mean signal age over controller edges carrying at least one fresh sample - type float scalar
    # each accepted mode specifies how a controller reduces the released block to one measurement.
    if mode not in ("mean", "latest"):
        raise ValueError(f"measurement mode {mode!r}: mean | latest")
    controller_period, sample_period = int(period_ticks), int(adc_period_ticks)
    window = max(int(window_ticks), 1)
    # the two schedules recover their original relative phase after their least common multiple.
    cycle = controller_period * sample_period // math.gcd(controller_period, sample_period)
    ages = []
    # sample a full cycle after startup so that its first block has a preceding controller edge.
    for i in range(1, cycle // controller_period + 1):
        # the offset fixes controller phase while each successive edge advances one full controller period.
        edge = ctrl_phase_ticks + i * controller_period + cycle
        latest_end = edge - adc_latency_ticks
        previous_end = latest_end - controller_period
        # releases at this edge count, while releases on the previous edge were already consumed.
        sample_ends = [s for s in range(previous_end + 1, latest_end + 1) if (s - adc_phase_ticks) % sample_period == 0]
        # an edge without a sample supplies no new measurement whose age can be averaged.
        if not sample_ends:
            continue
        # end-of-tick sampling puts the window midpoint (window-1)/2 ticks before its last interval endpoint.
        sample_ages = [edge - (s - 0.5 * (window - 1)) + afe_tau_ticks for s in sample_ends]
        # the newest sample minimizes age, whereas the block mean weights each released sample equally.
        ages.append(float(np.mean(sample_ages)) if mode == "mean" else float(min(sample_ages)))
    # a schedule without a release cannot define a measurement age.
    if not ages:
        raise ValueError("no monitor sample reaches the controller (ADC period longer than the lcm pattern?)")
    return float(np.mean(ages))


# discretize a continuous linear state equation exactly for an input held constant over the sample period.
def assembly_zero_order_hold(
    Ac: np.ndarray,  # Ac = dynamics (state per state per s) - continuous state generator, shape (states, states) - type ndarray
    Bc: np.ndarray,  # Bc = inputs (state per input per s) - continuous input map, shape (states, inputs) - type ndarray
    Ts: float,  # Ts = sample interval (s) - time during which the input is held fixed - type float scalar
) -> tuple[
    np.ndarray,  # return[0] = transition (state per state) - homogeneous state propagation, shape (states, states) - type ndarray
    np.ndarray,  # return[1] = input map (state per input) - accumulated held-input forcing, shape (states, inputs) - type ndarray
]:
    states, inputs = Bc.shape
    # append the constant inputs as extra states with zero derivative.
    generator = np.zeros((states + inputs, states + inputs))
    generator[:states, :states] = Ac * Ts
    generator[:states, states:] = Bc * Ts
    transition = sla.expm(generator)
    # the upper blocks give exp(Ac*Ts) and the integral of exp(Ac*t)*Bc from zero to Ts.
    return (
        transition[:states, :states],
        transition[:states, states:],
    )


# split the held-input forcing between consecutive commands when a pure delay is fractional in sample periods.
def assembly_delayed_zero_order_hold(
    Ac: np.ndarray,  # Ac = dynamics (state per state per s) - continuous state generator, shape (states, states) - type ndarray
    Bc: np.ndarray,  # Bc = inputs (state per input per s) - continuous input map, shape (states, inputs) - type ndarray
    Ts: float,  # Ts = period (s) - interval between held input commands - type float scalar
    delay_s: float,  # delay_s = delay (s) - elapsed time between an input command and its effect - type float scalar
) -> tuple[
    np.ndarray,  # return[0] = Phi (state per state) - full-period homogeneous transition, shape (states, states) - type ndarray
    np.ndarray,  # return[1] = Gamma0 (state per input) - contribution from input k-q, shape (states, inputs) - type ndarray
    np.ndarray,  # return[2] = Gamma1 (state per input) - contribution from input k-q-1, shape (states, inputs) - type ndarray
    int,  # return[3] = q (sample periods) - whole-period part of the input delay - type int scalar
    float,  # return[4] = r (s) - remaining delay after the whole periods - type float scalar
]:
    # negative delay would require a future command.
    if delay_s < 0:
        raise ValueError("delay must be >= 0")
    # tolerate rounding at integer-period boundaries when splitting the delay into q*Ts + r.
    q = int(math.floor(delay_s / Ts + 1e-12))
    r = delay_s - q * Ts
    # treat a negligible remainder or a tiny negative roundoff as an exact integer delay.
    if r < 1e-15 * Ts:
        r = 0.0
    Phi, _ = assembly_zero_order_hold(Ac, Bc, Ts)
    # the newer delayed input acts over the final Ts-r seconds of the step.
    P1, G0 = assembly_zero_order_hold(Ac, Bc, Ts - r)
    # a fractional remainder keeps the previous command active during the first r seconds.
    if r > 0:
        _, Gr = assembly_zero_order_hold(Ac, Bc, r)
        # propagate the earlier forcing through the final Ts-r seconds to the step endpoint.
        G1 = P1 @ Gr
    else:
        # an integer delay leaves no part of the step driven by the previous command.
        G1 = np.zeros_like(G0)
    return (
        Phi,
        G0,
        G1,
        q,
        r,
    )


# linear model
# hold a single-ring model in deviations from the operating point.
# a/B are exact held-input discretizations at Ts, without delay.
# C/D equal continuous Cc/Dc.
# Ac/Bc are the continuous dynamics.
# iterating yields (A, B, C, D, delay_ticks).
# inputs are heater_code and ring_temperature_disturbance_k.
# outputs are monitor_code and detuning_m.
# op contains the whole bank's StaticPoint.
# ring selects this model's entries.
# dt_s is the plant tick.
# delay_exact_ticks=tau_u_ticks+tau_m_ticks.
# delay_ticks is its rounded value.
# use delayed to include the fractional heater-input delay in the state dynamics.
@dataclass(frozen=True)
class LinearModel:
    A: np.ndarray
    B: np.ndarray
    C: np.ndarray
    D: np.ndarray
    delay_ticks: int
    Ac: np.ndarray
    Bc: np.ndarray
    Cc: np.ndarray
    Dc: np.ndarray
    Ts: float
    dt_s: float
    delay_exact_ticks: float
    tau_u_ticks: float
    tau_m_ticks: float
    ring: int
    op: StaticPoint
    x_names: tuple = ()
    u_names: tuple = ("heater_code", "ring_temperature_disturbance_k")
    y_names: tuple = ("monitor_code", "detuning_m")
    meta: dict = field(default_factory=dict)

    # expose the four undelayed discrete matrices followed by rounded loop delay in plant ticks.
    def __iter__(
        self: LinearModel,  # self = model (mixed units) - linearization of one ring at its nominal operating point - type LinearModel
    ) -> Iterator:  # return = components (mixed units) - state, input, output and feedthrough matrices followed by integer loop delay - type Iterator
        # unpacking a model yields the undelayed discrete system in state-space order, then the rounded delay.
        return iter((self.A, self.B, self.C, self.D, self.delay_ticks))

    # operating-point scalars of this ring
    # Heater code at the operating point (float, ideal DAC).
    @property
    def helper_equilibrium_heater_code(
        self: LinearModel,  # self = model (mixed units) - linearization of one ring at its nominal operating point - type LinearModel
    ) -> float:  # return = handoff command (heater codes) - ideal DAC code at this ring’s operating point - type float
        # each ring has its own equilibrium heater offset within the bank operating point.
        return float(self.op.heater_code[self.ring])

    # Ideal monitor code at the operating point.
    @property
    def helper_equilibrium_monitor_code(
        self: LinearModel,  # self = model (mixed units) - linearization of one ring at its nominal operating point - type LinearModel
    ) -> float:  # return = monitor baseline (ADC codes) - ideal monitor reading at this ring’s operating point - type float
        # select the monitor baseline belonging to this ring’s small-signal response.
        return float(self.op.y_code[self.ring])

    # Detuning delta at the operating point (m).
    @property
    def helper_equilibrium_detuning_m(
        self: LinearModel,  # self = model (mixed units) - linearization of one ring at its nominal operating point - type LinearModel
    ) -> float:  # return = detuning (m) - operating-point resonance wavelength minus assigned laser wavelength - type float
        # the bank stores one resonance offset relative to each ring’s assigned line.
        return float(self.op.detuning_m[self.ring])

    # 1 + G|P'| at the operating point - the factor that divides the heater-to-detuning DC gain.
    @property
    def helper_selfheat_factor(
        self: LinearModel,  # self = model (mixed units) - linearization of one ring at its nominal operating point - type LinearModel
    ) -> float:  # return = self-heating factor (1) - denominator reducing static tuning gain on the negative-feedback flank - type float
        # select this ring’s factor 1 minus its optical thermal loop gain.
        return float(self.op.physics_selfheat_factor[self.ring])

    # the whole loop delay tau = tau_u + tau_m in seconds (fraction included).
    @property
    def helper_loop_delay_s(
        self: LinearModel,  # self = model (mixed units) - linearization of one ring at its nominal operating point - type LinearModel
    ) -> float:  # return = loop delay (s) - sum of actuation and mean measurement delay including fractional ticks - type float
        # multiplying plant ticks by seconds per tick preserves fractional latency.
        return self.delay_exact_ticks * self.dt_s

    # Continuous DC gain (2 outputs x 2 inputs) = D - C A^-1 B.
    def solver_static_gain(
        self: LinearModel,  # self = model (mixed units) - linearization of one ring at its nominal operating point - type LinearModel
    ) -> np.ndarray:  # return = static gain (output units per input unit) - steady-state output deviations per constant input deviation, shape (outputs, inputs) - type np.ndarray
        # at steady state Ac*x + Bc*u = 0, so substituting x = -solve(Ac, Bc)*u gives the output gain.
        return self.Dc - self.Cc @ np.linalg.solve(self.Ac, self.Bc)

    # Continuous transfer matrix (F, 2, 2) at f_hz - the heater column carries e^{-s tau} when with_delay.
    def solver_frequency_response(
        self: LinearModel,  # self = model (mixed units) - linearization of one ring at its nominal operating point - type LinearModel
        f_hz: ArrayLike,  # f_hz = frequencies (Hz) - scalar or vector of sinusoidal input frequencies - type ArrayLike
        with_delay: bool = True,  # with_delay = heater delay (1) - include command and measurement delay on the heater input - type bool
    ) -> np.ndarray:  # return = transfer (output units per input unit) - complex gain with shape (frequencies, outputs, inputs) - type np.ndarray
        f = np.atleast_1d(np.asarray(f_hz, float))
        n = self.Ac.shape[0]
        out = np.zeros((f.size, self.Cc.shape[0], self.Bc.shape[1]), complex)
        # evaluate the transfer matrix independently at each requested sinusoidal frequency.
        for i, fi in enumerate(f):
            # convert cycles per second to the imaginary Laplace frequency in radians per second.
            s = 2j * math.pi * fi
            out[i] = self.Dc + self.Cc @ np.linalg.solve(s * np.eye(n) - self.Ac, self.Bc)
            # only the heater command follows the delayed signal path.
            if with_delay:
                # a pure time delay adds phase through exp(-s*tau) without changing sinusoidal magnitude.
                out[i, :, 0] *= np.exp(-s * self.helper_loop_delay_s)
        return out

    # Continuous unit-step responses (T, 2) of both outputs to input `input_index` (heater - per code).
    def solver_step_response(
        self: LinearModel,  # self = model (mixed units) - linearization of one ring at its nominal operating point - type LinearModel
        t_s: ArrayLike,  # t_s = times (s) - scalar or vector of elapsed times after a unit input step - type ArrayLike
        input_index: int = 0,  # input_index = input (1) - zero for heater code or one for the ring-temperature disturbance - type int
        with_delay: bool = True,  # with_delay = heater delay (1) - include command and measurement delay on the heater input - type bool
    ) -> np.ndarray:  # return = step (output units per selected input unit) - responses to a unit step, shape (times, outputs) - type np.ndarray
        t = np.atleast_1d(np.asarray(t_s, float))
        # only a heater-input step waits for the actuator and observation delay.
        tau = self.helper_loop_delay_s if (with_delay and input_index == 0) else 0.0
        out = np.zeros((t.size, self.Cc.shape[0]))
        # select the forcing direction corresponding to a unit change of the requested input.
        b = self.Bc[:, input_index:input_index + 1]
        # evaluate the elapsed response independently at each requested observation time.
        for i, ti in enumerate(t):
            # the physical plant has experienced the input only since its delayed arrival.
            te = ti - tau
            # the pre-step convention reports the baseline through the instant the delayed command arrives.
            if te <= 0:
                continue
            _, g = assembly_zero_order_hold(self.Ac, b, te)
            # apply the readout to the integrated forcing and add instantaneous input feedthrough.
            out[i] = (self.Cc @ g)[:, 0] + self.Dc[:, input_index]
        return out

    # Length q + 1 of the heater-code delay line of `delayed` (q = floor(tau / Ts)).
    def helper_delay_history_length(
        self: LinearModel,  # self = model (mixed units) - linearization of one ring at its nominal operating point - type LinearModel
        Ts: float | None = None,  # Ts = sample interval (s) - requested input hold interval or None to use the design period - type float | None
    ) -> int:  # return = history length (samples) - past heater codes needed to represent the fractional input delay - type int
        # use the design sampling period unless the delay line will run on a different clock.
        Ts = self.Ts if Ts is None else float(Ts)
        # the fractional interval can retain part of the command one sample older than the whole-period delay.
        return int(math.floor(self.helper_loop_delay_s / Ts + 1e-12)) + 1

    # exact discrete model with the loop delay on the heater input (fractional part included).
    # state z concatenates x and the delayed heater codes u[k-1] through u[k-nd].
    # nd=max(q+1,n_delay) pads unused states so rings and worlds share a state size.
    # the disturbance input in column 1 is not delayed.
    # returns (Phi (nz, nz), Gu (nz,), Gd (nz,), C (ny, nz), Dd (ny,), nd) with z[k+1] = Phi z[k] + Gu u[k] + Gd d[k], y[k] = C z[k] + Dd d[k].
    def assembly_delayed_model(
        self: LinearModel,  # self = model (mixed units) - linearization of one ring at its nominal operating point - type LinearModel
        Ts: float | None = None,  # Ts = sample interval (s) - requested input hold interval or None to use the design period - type float | None
        outputs: Sequence[int] = (0, 1),  # outputs = output rows (1) - indices of monitor code and detuning outputs in the requested order - type Sequence[int]
        n_delay: int | None = None,  # n_delay = minimum history (samples) - optional lower bound on the shift-register length for a common bank layout - type int | None
    ) -> tuple[
        np.ndarray,  # return[0] = transition (state per state) - one-step dynamics, shape (augmented states, augmented states) - type np.ndarray
        np.ndarray,  # return[1] = heater input (state per heater code) - immediate heater-command forcing, length augmented states - type np.ndarray
        np.ndarray,  # return[2] = disturbance input (state per K) - instantaneous disturbance forcing, length augmented states - type np.ndarray
        np.ndarray,  # return[3] = readout (output per state) - selected rows for monitor or detuning, shape (outputs, augmented states) - type np.ndarray
        np.ndarray,  # return[4] = feedthrough (output per K) - direct disturbance contribution, length selected outputs - type np.ndarray
        int,  # return[5] = history length (samples) - number of stored heater commands - type int
    ]:
        # the period used for discretization must match the update clock of the delay registers.
        Ts = self.Ts if Ts is None else float(Ts)
        Ac, Bc = self.Ac, self.Bc
        n = Ac.shape[0]
        Phi, G0, G1, q, r = assembly_delayed_zero_order_hold(Ac, Bc[:, :1], Ts, self.helper_loop_delay_s)
        _, Gd = assembly_zero_order_hold(Ac, Bc[:, 1:2], Ts)
        nd = max(q + 1, 0 if n_delay is None else int(n_delay))      # u[k-1] .. u[k-q-1] (+ padding)
        nz = n + nd
        Pz = np.zeros((nz, nz))
        Pz[:n, :n] = Phi
        Gu = np.zeros(nz)
        # u[k - q] enters through G0, u[k - q - 1] through G1
        if q == 0:
            Gu[:n] = G0[:, 0]
            Pz[:n, n] = G1[:, 0]                     # u[k-1] is state n
        else:
            Pz[:n, n + q - 1] = G0[:, 0]             # u[k-q]   is state n + q - 1
            Pz[:n, n + q] = G1[:, 0]                 # u[k-q-1] is state n + q
        # shift register - u[k-1] <- u[k].
        # delayed registers - u[k-j-1] <- u[k-j].
        Gu[n] = 1.0
        # shift every older command one register further into history each sample.
        for j in range(1, nd):
            # row j copies the previous value of row j-1.
            Pz[n + j, n + j - 1] = 1.0
        Gdz = np.zeros(nz)
        Gdz[:n] = Gd[:, 0]
        oi = list(outputs)
        C = np.zeros((len(oi), nz))
        # the output reads the physical state directly, while command history influences its future evolution.
        C[:, :n] = self.Cc[oi]
        Dd = self.Dc[oi, 1].copy()
        return (
            Pz,
            Gu,
            Gdz,
            C,
            Dd,
            nd,
        )
