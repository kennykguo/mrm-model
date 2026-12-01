# Find the modulation target and linearize the delayed temperature and sensor response.
from __future__ import annotations

import math
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field

import numpy as np
import scipy.linalg as sla

from mrm.control.design_models.equilibrium import (
    StaticPoint,
)


# delays and discretization
# return mean monitor-information age in ticks over one controller/ADC phase pattern.
# a sample ending at s averages W plant intervals.
# optics uses each interval's end temperature, so its mean state time is s-(W-1)/2.
# the sample releases at s+adc_latency_ticks.
# a controller edge receives samples released since the previous edge.
# 'mean' uses the block-mean age.
# 'latest' uses the youngest sample.
# average over the least common
# multiple of controller and ADC periods, away from startup.
# an RC AFE uses W=1 plus afe_tau_ticks.
# ADC phase can differ by ring when a converter is shared.
def measurement_age_ticks(period_ticks: int, adc_period_ticks: int, adc_latency_ticks: int, window_ticks: int, *,
                          adc_phase_ticks: int = 0, ctrl_phase_ticks: int = 0, mode: str = "mean",
                          afe_tau_ticks: float = 0.0) -> float:
    if mode not in ("mean", "latest"):
        raise ValueError(f"measurement mode {mode!r}: mean | latest")
    P, Pa = int(period_ticks), int(adc_period_ticks)
    W = max(int(window_ticks), 1)
    lcm = P * Pa // math.gcd(P, Pa)
    ages = []
    for i in range(1, lcm // P + 1):
        k = ctrl_phase_ticks + i * P + lcm      # far from t = 0
        s_hi = k - adc_latency_ticks           # released at or before k
        s_lo = k - P - adc_latency_ticks       # released after the previous edge
        js = [s for s in range(s_lo + 1, s_hi + 1) if (s - adc_phase_ticks) % Pa == 0]
        if not js:
            continue
        a = [k - (s - 0.5 * (W - 1)) + afe_tau_ticks for s in js]
        ages.append(float(np.mean(a)) if mode == "mean" else float(min(a)))
    if not ages:
        raise ValueError("no monitor sample reaches the controller (ADC period longer than the lcm pattern?)")
    return float(np.mean(ages))


# exact zero-order-hold discretization - (Phi, Gamma) = (e^{A Ts}, int_0^Ts e^{A s} ds B).
def discretize_zoh(Ac, Bc, Ts: float):
    n, m = Bc.shape
    M = np.zeros((n + m, n + m))
    M[:n, :n] = Ac * Ts
    M[:n, n:] = Bc * Ts
    E = sla.expm(M)
    return E[:n, :n], E[:n, n:]


# discretize dx/dt=A*x+B*u(t-delay_s) exactly for inputs held over Ts.
# write delay_s=q*Ts+r with 0<=r<Ts.
# then x[k+1] = Phi*x[k] + Gamma0*u[k-q] + Gamma1*u[k-q-1]
# Gamma0 integrates exp(A*s)*B from zero to Ts-r.
# Gamma1 is exp(A*(Ts-r)) times that integral from zero to r.
# return (Phi, Gamma0, Gamma1, q, r).
# this is the modified z-transform treatment in Franklin, Powell, and Workman, Digital Control of Dynamic Systems, section 4.3.3.
def delay_discretize(Ac, Bc, Ts: float, delay_s: float):
    if delay_s < 0:
        raise ValueError("delay must be >= 0")
    q = int(math.floor(delay_s / Ts + 1e-12))
    r = delay_s - q * Ts
    if r < 1e-15 * Ts:
        r = 0.0
    Phi, _ = discretize_zoh(Ac, Bc, Ts)
    P1, G0 = discretize_zoh(Ac, Bc, Ts - r)
    if r > 0:
        _, Gr = discretize_zoh(Ac, Bc, r)
        G1 = P1 @ Gr
    else:
        G1 = np.zeros_like(G0)
    return Phi, G0, G1, q, r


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

    def __iter__(self) -> Iterator:
        return iter((self.A, self.B, self.C, self.D, self.delay_ticks))

    # operating-point scalars of this ring
    # Heater code at the operating point (float, ideal DAC).
    @property
    def u0(self) -> float:
        return float(self.op.heater_code[self.ring])

    # Ideal monitor code at the operating point.
    @property
    def y0(self) -> float:
        return float(self.op.y_code[self.ring])

    # Detuning delta at the operating point (m).
    @property
    def detuning0_m(self) -> float:
        return float(self.op.detuning_m[self.ring])

    # 1 + G|P'| at the operating point - the factor that divides the heater-to-detuning DC gain.
    @property
    def selfheat_factor(self) -> float:
        return float(self.op.selfheat_factor[self.ring])

    # the whole loop delay tau = tau_u + tau_m in seconds (fraction included).
    @property
    def delay_s(self) -> float:
        return self.delay_exact_ticks * self.dt_s

    # Continuous DC gain (2 outputs x 2 inputs) = D - C A^-1 B.
    def dc_gain(self) -> np.ndarray:
        return self.Dc - self.Cc @ np.linalg.solve(self.Ac, self.Bc)

    # Continuous transfer matrix (F, 2, 2) at f_hz - the heater column carries e^{-s tau} when with_delay.
    def frequency_response(self, f_hz, with_delay: bool = True) -> np.ndarray:
        f = np.atleast_1d(np.asarray(f_hz, float))
        n = self.Ac.shape[0]
        out = np.zeros((f.size, self.Cc.shape[0], self.Bc.shape[1]), complex)
        for i, fi in enumerate(f):
            s = 2j * math.pi * fi
            out[i] = self.Dc + self.Cc @ np.linalg.solve(s * np.eye(n) - self.Ac, self.Bc)
            if with_delay:
                out[i, :, 0] *= np.exp(-s * self.delay_s)
        return out

    # Continuous unit-step responses (T, 2) of both outputs to input `input_index` (heater - per code).
    def step_response(self, t_s, input_index: int = 0, with_delay: bool = True) -> np.ndarray:
        t = np.atleast_1d(np.asarray(t_s, float))
        tau = self.delay_s if (with_delay and input_index == 0) else 0.0
        out = np.zeros((t.size, self.Cc.shape[0]))
        b = self.Bc[:, input_index:input_index + 1]
        for i, ti in enumerate(t):
            te = ti - tau
            if te <= 0:
                continue
            _, g = discretize_zoh(self.Ac, b, te)
            out[i] = (self.Cc @ g)[:, 0] + self.Dc[:, input_index]
        return out

    # Length q + 1 of the heater-code delay line of `delayed` (q = floor(tau / Ts)).
    def n_delay(self, Ts: float | None = None) -> int:
        Ts = self.Ts if Ts is None else float(Ts)
        return int(math.floor(self.delay_s / Ts + 1e-12)) + 1

    # exact discrete model with the loop delay on the heater input (fractional part included).
    # state z concatenates x and the delayed heater codes u[k-1] through u[k-nd].
# nd=max(q+1,n_delay) pads unused states so rings and worlds share a state size.
# the disturbance input in column 1 is not delayed.
    # returns (Phi (nz, nz), Gu (nz,), Gd (nz,), C (ny, nz), Dd (ny,), nd) with z[k+1] = Phi z[k] + Gu u[k] + Gd d[k], y[k] = C z[k] + Dd d[k].
    def delayed(self, Ts: float | None = None, outputs: Sequence[int] = (0, 1), n_delay: int | None = None):
        Ts = self.Ts if Ts is None else float(Ts)
        Ac, Bc = self.Ac, self.Bc
        n = Ac.shape[0]
        Phi, G0, G1, q, r = delay_discretize(Ac, Bc[:, :1], Ts, self.delay_s)
        _, Gd = discretize_zoh(Ac, Bc[:, 1:2], Ts)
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
        for j in range(1, nd):
            Pz[n + j, n + j - 1] = 1.0
        Gdz = np.zeros(nz)
        Gdz[:n] = Gd[:, 0]
        oi = list(outputs)
        C = np.zeros((len(oi), nz))
        C[:, :n] = self.Cc[oi]
        Dd = self.Dc[oi, 1].copy()
        return Pz, Gu, Gdz, C, Dd, nd
