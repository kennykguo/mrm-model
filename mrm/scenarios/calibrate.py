# fit aggressor heater power that reproduces a target at the victim ring.
# published plots give temperature or resonance motion.
# the plant takes heater power in W.
# `calibrate_scenario` fills each pending aggressor with power.
# `calibrate_aggressor_power` performs the fit.
# `foster_from_system` extracts the thermal path without importing the thermal module here.
# first determine what the plotted temperature means.
# resonance referencing uses the published 15 GHz/K conversion to recover a wavelength target.
# invert the model's integrated temperature sensitivity to find the required ring rise.
# the plant's forward temperature law then reproduces that wavelength target.
# temperature referencing instead divides the plotted rise by the thermometer fraction.
# it does not apply a resonance conversion to the target.
# represent power by linearly joined knots.
# a thermal response matrix maps knot powers to temperature at the fit times.
# solve bounded least squares with a smoothness penalty.
# heater power cannot be negative.
# an optional upper bound represents the heater limit.
# periodic targets use periodic steady state.
# one-shot targets start from rest.
# report residuals in K and, for resonance targets, m.
# a target that requires rapid cooling can leave a large residual.
# retain that error and the assumed thermal response in the calibrated record.

from __future__ import annotations

import math
import warnings
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from scipy.optimize import lsq_linear

from mrm.scenarios import generators
from mrm.units import C0

__all__ = [
    "LM_DLAMBDA_DT_M_PER_K", "LAMBDA_REF_M", "FosterResponse", "foster_from_system", "AggressorTarget",
    "resonance_to_rise_k", "rise_to_resonance_m", "CalibratedWaveform", "periodic_response_matrix",
    "transient_response_matrix", "calibrate_aggressor_power", "calibrate_scenario", "simulate_foster_foh",
]

# Reference wavelength of the G26 O-band grid, m - 1310 nm (channel_plan centre, c/1310 nm = 228.849 THz - LM26-P).
LAMBDA_REF_M = 1310e-9
# Lightmatter's printed ~15 GHz/degC (an aside in the LM26-P paper, section 1) as a wavelength sensitivity at 1310 nm, m/K - 15e9 * lambda^2 / c = 85.86 pm/K.
# Used only to express a printed degC as a resonance shift.
LM_DLAMBDA_DT_M_PER_K = 15.0e9 * LAMBDA_REF_M ** 2 / C0


# thermal responses

# a thermal path written as a sum of exponential step responses in K/W.
# `g(t) = sum(r_k * (1 - exp(-t/tau_k)))` for positive time.
# `taus_s` and `res_k_per_w` are equally sized vectors.
# time constants must be positive.
# residues may have mixed signs when source and observer differ.
# `info` holds provenance copied into the calibration record.
@dataclass(frozen=True, eq=False)
class FosterResponse:
    taus_s: np.ndarray
    res_k_per_w: np.ndarray
    info: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        time_constants_s = np.atleast_1d(np.asarray(self.taus_s, dtype=np.float64))
        residues_k_per_w = np.atleast_1d(np.asarray(self.res_k_per_w, dtype=np.float64))
        if time_constants_s.shape != residues_k_per_w.shape or time_constants_s.ndim != 1:
            raise ValueError("taus_s and res_k_per_w must be 1-D arrays of the same length")
        if np.any(~(time_constants_s > 0)) or not np.all(np.isfinite(residues_k_per_w)):
            raise ValueError("taus must be > 0 and residues finite")
        object.__setattr__(self, "taus_s", time_constants_s)
        object.__setattr__(self, "res_k_per_w", residues_k_per_w)

    # g(t) in K/W (0 for t <= 0).
    def step(self, t_s) -> np.ndarray:
        time_s = np.asarray(t_s, dtype=np.float64)[..., None]
        rise_per_w = np.sum(self.res_k_per_w * -np.expm1(-np.clip(time_s, 0, None) / self.taus_s), axis=-1)
        return np.where(time_s[..., 0] > 0, rise_per_w, 0.0)

    # return the integral of the step response in K s/W, zero before time zero.
    # use a series for small time relative to each time constant to avoid loss of precision when nearly equal terms would otherwise be subtracted.
    def ramp(self, t_s) -> np.ndarray:
        time_s = np.clip(np.asarray(t_s, dtype=np.float64), 0.0, None)[..., None]
        y = time_s / self.taus_s
        series = time_s * y * (0.5 - y / 6.0 + y * y / 24.0)
        exact = time_s + self.taus_s * np.expm1(-y)
        integrated_response = np.sum(self.res_k_per_w * np.where(y < 1e-3, series, exact), axis=-1)
        return integrated_response

    # steady-state rise per watt, K/W (g at t = infinity).
    def dc(self) -> float:
        return float(np.sum(self.res_k_per_w))

    # jSON-friendly description, stored in the calibration record.
    def describe(self) -> dict:
        return {"form": "foster", "taus_s": self.taus_s.tolist(), "res_k_per_w": self.res_k_per_w.tolist(),
                **dict(self.info)}


# a FosterResponse (made from any object with taus_s / res_k_per_w), or the callable step response itself.
def _as_response(r) -> FosterResponse | Callable:
    if isinstance(r, FosterResponse):
        return r
    if hasattr(r, "taus_s") and hasattr(r, "res_k_per_w"):
        return FosterResponse(r.taus_s, r.res_k_per_w)
    if callable(r):
        return r
    raise TypeError("a response must be a FosterResponse, an object with taus_s/res_k_per_w, or a callable step "
                    "response g(t) in K/W")


# extract the aggressor-to-victim thermal path for each world.
# select poles by source and observer indices, without importing their class.
# drop residues at or below the requested absolute threshold in K/W.
# return one `FosterResponse` per world.
def foster_from_system(system, *, victim_ring: int, site: str, observer: str = "ring_mode_weighted",
                       min_abs_res_k_per_w: float = 0.0) -> list[FosterResponse]:
    observer_index = system.helper_observer_index(observer, ring=victim_ring)
    source_index = system.helper_source_index("aggressor", name=site)
    path_indices = np.flatnonzero((np.asarray(system.lag_obs) == observer_index) & (np.asarray(system.lag_src) == source_index))
    if path_indices.size == 0:
        raise ValueError(f"no thermal path from aggressor {site!r} to {observer} of ring {victim_ring}")
    taus = np.asarray(system.taus_s)[:, path_indices]
    residues = np.asarray(system.res_k_per_w)[:, path_indices]
    out = []
    for b in range(taus.shape[0]):
        keep = np.abs(residues[b]) > min_abs_res_k_per_w
        out.append(FosterResponse(taus[b, keep], residues[b, keep],
                                  info={"source": f"thermal system: aggressor {site} -> {observer}[{victim_ring}]",
                                        "world": b}))
    return out


# target

# invert the temperature law to turn a wavelength shift in m into a rise in K.
# start at `t_base_k`.
# sensitivity is `s0 * (1 + beta*(T - T_ref))`.
# its integral gives `shift = b*x + a*x*x` for rise x, with `a = s0*beta/2` and `b = s0*(1 + beta*(T_base - T_ref))`.
# use `2*shift / (b + sqrt(b*b + 4*a*shift))` to avoid cancellation.
# reject an unreachable shift or nonpositive starting sensitivity.
# when the reference temperature is omitted, use the starting temperature.
def resonance_to_rise_k(shift_m, *, s0_m_per_k, beta_per_k: float = 0.0, t_ref_k: float | None = None,
                        t_base_k: float) -> np.ndarray:
    shift = np.asarray(shift_m, dtype=np.float64)
    reference_k = t_base_k if t_ref_k is None else t_ref_k
    b = s0_m_per_k * (1.0 + beta_per_k * (t_base_k - reference_k))
    a = 0.5 * s0_m_per_k * beta_per_k
    discriminant = b * b + 4.0 * a * shift
    if np.any(discriminant < 0) or np.any(b <= 0):
        raise ValueError("the resonance target is outside the range the model's s(T) can reach")
    return 2.0 * shift / (b + np.sqrt(discriminant))


# integrate the same temperature sensitivity to map ring rise in K to shift in m.
def rise_to_resonance_m(rise_k, *, s0_m_per_k, beta_per_k: float = 0.0, t_ref_k: float | None = None,
                        t_base_k: float) -> np.ndarray:
    x = np.asarray(rise_k, dtype=np.float64)
    reference_k = t_base_k if t_ref_k is None else t_ref_k
    return s0_m_per_k * ((1.0 + beta_per_k * (t_base_k - reference_k)) * x + 0.5 * beta_per_k * x * x)


# a plotted temperature trajectory plus an interpretation of that temperature.
# `form` selects a rectified sine, trapezoid, or linearly interpolated table.
# `period_s` repeats the target.
# None selects a one-shot target whose positive `horizon_s` gives its duration.
# all stored temperatures are in K.
# `t_base_k` is the aggressor-off temperature.
# the plotted excursion is the trajectory minus that base.
# `units` selects resonance or temperature referencing.
# `s_ref_m_per_k` converts plotted temperatures to wavelength shifts for resonance referencing.
# `thermometer_fraction` converts a thermometer rise to ring rise for temperature referencing.
# name and provenance metadata enter the fingerprint.
@dataclass(frozen=True, eq=False)
class AggressorTarget:

    units: str = "resonance"
    form: str = "rectified_sine"
    period_s: float | None = 0.1307
    t_base_k: float = 298.15
    t_max_k: float = 386.75
    t_low_k: float = 298.15
    delta_k: float = 88.5
    rise_s: float = 0.0
    high_s: float = 0.0
    fall_s: float = 0.0
    phase_s: float = 0.0
    table_t_s: Any = None
    table_k: Any = None
    horizon_s: float | None = None
    s_ref_m_per_k: float = LM_DLAMBDA_DT_M_PER_K
    thermometer_fraction: float = 1.0
    name: str = ""
    provenance: str = "read-off"
    source: str = ""
    note: str = ""

    def __post_init__(self):
        if self.units not in ("resonance", "temperature"):
            raise ValueError(f"target units must be resonance or temperature, got {self.units!r}")
        if self.form not in ("rectified_sine", "trapezoid", "table"):
            raise ValueError(f"unknown target form {self.form!r}")
        if self.period_s is None and not (self.horizon_s and self.horizon_s > 0):
            raise ValueError("a one-shot target (period_s None) needs horizon_s > 0")
        if self.period_s is not None and not self.period_s > 0:
            raise ValueError("period_s must be > 0")
        if self.form == "trapezoid":
            period = self.period_s if self.period_s is not None else math.inf
            if min(self.rise_s, self.high_s, self.fall_s) < 0 or self.rise_s + self.high_s + self.fall_s > period:
                raise ValueError("trapezoid rise/high/fall must be >= 0 and fit in the period")
        if self.form == "table":
            times_s = np.asarray(self.table_t_s, dtype=np.float64)
            temperatures_k = np.asarray(self.table_k, dtype=np.float64)
            if times_s.ndim != 1 or times_s.shape != temperatures_k.shape or times_s.size < 2 or np.any(np.diff(times_s) <= 0):
                raise ValueError("table target needs increasing table_t_s and table_k of equal length")
        if not 0 < self.thermometer_fraction <= 1.0:
            raise ValueError("thermometer_fraction must be in (0, 1]")
        if not self.s_ref_m_per_k > 0:
            raise ValueError("s_ref_m_per_k must be > 0")

    # the printed trajectory and the targets derived from it printed temperature T_p(t) in K.
    def printed_k(self, t_s) -> np.ndarray:
        x = np.asarray(t_s, dtype=np.float64) + self.phase_s
        if self.form == "rectified_sine":
            return self.t_max_k - self.delta_k * generators.helper_rectified_sine_profile(x, self.period_s)
        if self.form == "trapezoid":
            period = self.period_s if self.period_s is not None else 1e300
            return self.t_low_k + self.delta_k * generators.helper_trapezoid_profile(x, period, self.rise_s, self.high_s,
                self.fall_s)
        times_s = np.asarray(self.table_t_s, dtype=np.float64)
        temperatures_k = np.asarray(self.table_k, dtype=np.float64)
        if self.period_s is not None:
            x = times_s[0] + np.mod(x - times_s[0], self.period_s)
            return np.interp(x, np.append(times_s, times_s[0] + self.period_s), np.append(temperatures_k,
                temperatures_k[0]))
        return np.interp(x, times_s, temperatures_k)

    # t_p(t) - t_base_k (K).
    def excursion_k(self, t_s) -> np.ndarray:
        return self.printed_k(t_s) - self.t_base_k

    # resonance target s_ref (T_p - T_base), m (`resonance` referencing).
    def resonance_m(self, t_s) -> np.ndarray:
        return self.s_ref_m_per_k * self.excursion_k(t_s)

    # return the ring rise in K needed to reproduce the target at the given times.
    # for resonance referencing, invert the model's temperature law once.
    # start at `ring_t0_k`, or the target base when omitted.
    # use lock temperature to model an already locked ring.
    # temperature-dependent sensitivity makes this differ from the heater-off result by about six percent for a 50 K offset at the g26 beta.
    # first order removes that difference.
    # temperature referencing instead divides the plotted excursion by the thermometer fraction.
    def ring_rise_k(self, t_s, *, s0_m_per_k=None, beta_per_k: float = 0.0, t_ref_k: float | None = None,
                    ring_t0_k: float | None = None):
        if self.units == "temperature":
            return self.excursion_k(t_s) / self.thermometer_fraction
        if s0_m_per_k is None:
            raise ValueError("a resonance target needs the model's dlambda/dT (s0_m_per_k, beta_per_k, t_ref_k)")
        return resonance_to_rise_k(self.resonance_m(t_s), s0_m_per_k=s0_m_per_k, beta_per_k=beta_per_k,
                                   t_ref_k=t_ref_k, t_base_k=self.t_base_k if ring_t0_k is None else ring_t0_k)

    # peak |dT_p/dt| of the printed trajectory, K/s (rectified sine — pi delta / P).
    def peak_rate_k_per_s(self) -> float:
        if self.form == "rectified_sine":
            return math.pi * self.delta_k / self.period_s
        if self.form == "trapezoid":
            ramp_rates = [self.delta_k / x for x in (self.rise_s, self.fall_s) if x > 0]
            return max(ramp_rates) if ramp_rates else math.inf
        times_s = np.asarray(self.table_t_s, dtype=np.float64)
        temperatures_k = np.asarray(self.table_k, dtype=np.float64)
        return float(np.max(np.abs(np.diff(temperatures_k) / np.diff(times_s))))

    # mean |dT_p/dt| over one period (rectified sine — 2 delta / P).
    def mean_rate_k_per_s(self) -> float:
        if self.period_s is None:
            raise ValueError("mean rate needs a periodic target")
        t = np.linspace(0, self.period_s, 20001)
        return float(np.mean(np.abs(np.gradient(self.printed_k(t), t))))

    # jSON-friendly description (in the calibration record and the scenario fingerprint).
    def describe(self) -> dict:
        description = {k: getattr(self, k) for k in ("units", "form", "period_s", "t_base_k", "t_max_k", "t_low_k",
                                           "delta_k", "rise_s", "high_s", "fall_s", "phase_s", "horizon_s",
                                           "s_ref_m_per_k", "thermometer_fraction", "name", "provenance",
                                           "source", "note")}
        if self.form == "table":
            description["table_t_s"] = np.asarray(self.table_t_s, dtype=np.float64).tolist()
            description["table_k"] = np.asarray(self.table_k, dtype=np.float64).tolist()
        return description


# response matrices

# nodes and weights of n-point Gauss-Legendre quadrature on [0, 1].
def _gauss_legendre_01(n: int = 8):
    x, w = np.polynomial.legendre.leggauss(n)
    return 0.5 * (x + 1.0), 0.5 * w


# integrate a callable step response on a uniform time grid.
# return `R(m*delta)` in K s/W from zero through m_max.
# use eight-point Gauss-Legendre quadrature on each interval.
# subdivide the first interval geometrically near zero to capture thermal poles faster than the grid.
def _ramp_grid(step: Callable, delta: float, m_max: int) -> np.ndarray:
    nodes, weights = _gauss_legendre_01(8)
    interval_starts_s = np.arange(m_max, dtype=np.float64)[:, None] * delta
    sample_times_s = interval_starts_s + nodes[None, :] * delta
    step_values = np.asarray(step(sample_times_s.ravel()), dtype=np.float64).reshape(sample_times_s.shape)
    interval_integrals = delta * (step_values @ weights)
    # refine the first interval toward zero with geometric subintervals.
    edges = delta * np.concatenate([[0.0], 2.0 ** -np.arange(40, -1, -1)])
    first = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        graded_times_s = lo + nodes * (hi - lo)
        first += (hi - lo) * float(np.asarray(step(graded_times_s), dtype=np.float64) @ weights)
    if m_max > 0:
        interval_integrals[0] = first
    return np.concatenate([[0.0], np.cumsum(interval_integrals)])


# return the thermal response to one triangular power basis function in K/W.
# x is time from the knot center and D is knot spacing in seconds.
# the response is `(R(x+D) - 2*R(x) + R(x-D)) / D`.
# after the triangle ends, use a closed-form exponential tail to avoid subtracting large ramp responses.
def _foster_hat_response(resp: FosterResponse, x: np.ndarray, D: float) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    tau = resp.taus_s
    r = resp.res_k_per_w
    out = np.zeros_like(x)
    after_hat = x >= D
    if np.any(after_hat):
        tail_times_s = x[after_hat][:, None]
        q = -np.expm1(-D / tau)                                   # 1 - exp(-D/tau)
        out[after_hat] = np.sum(r * tau * np.exp(-(tail_times_s - D) / tau) * q * q, axis=1) / D
    during_hat = ~after_hat
    if np.any(during_hat):
        active_times_s = x[during_hat]
        out[during_hat] = (resp.ramp(active_times_s + D) - 2.0 * resp.ramp(active_times_s) + resp.ramp(active_times_s - D)) / D
    return out


# map periodic knot powers in W to steady-state temperature rise in K.
# return matrix A and response-truncation metadata.
# a has one column per knot and `n_knots*oversample` rows at the fit times.
# every column is a shifted response to a triangular basis function.
# Foster poles sum all previous periods as an exact geometric series.
# a callable response uses numerical ramp integration and a finite history based on its settling time.
# warn when that history reaches the 5000-period limit.
def periodic_response_matrix(resp, period_s: float, n_knots: int, oversample: int = 4, *,
                             settle_s: float | None = None) -> tuple[np.ndarray, dict]:
    resp = _as_response(resp)
    knot_count = int(n_knots)
    samples_per_knot = int(oversample)                                       # collocation points per knot
    period = float(period_s)
    knot_spacing_s = period / knot_count                                                     # knot spacing, s
    sample_count = knot_count * samples_per_knot                                                 # collocation points per period
    phase_times_s = np.arange(sample_count) * (knot_spacing_s / samples_per_knot)                                # grid of (s - t_j) mod P
    info: dict[str, Any] = {}
    if isinstance(resp, FosterResponse):
        tau = resp.taus_s
        r = resp.res_k_per_w
        q = -np.expm1(-knot_spacing_s / tau)
        # sum the response tails of all earlier periods as a geometric series.
        past_sum = np.sum(r * tau * q * q * np.exp(-(phase_times_s[:,
            None] + period - knot_spacing_s) / tau) / (-np.expm1(-period / tau)),
                          axis=1) / knot_spacing_s
        hat_response = _foster_hat_response(resp, phase_times_s, knot_spacing_s) + past_sum
        wrap = phase_times_s > period - knot_spacing_s                                          # the next period's hat has already started
        hat_response[wrap] += resp.ramp(phase_times_s[wrap] - period + knot_spacing_s) / knot_spacing_s
        info["truncation"] = "exact (closed-form geometric sum)"
    else:
        step = resp
        if settle_s is None:
            settle_s = _estimate_settle_time(step, period)
        past_periods = int(math.ceil(settle_s / period)) + 1                      # number of past periods to sum
        if past_periods > 5000:
            warnings.warn(f"response settles after {settle_s:.3g} s = {past_periods} periods; truncated at 5000",
                          RuntimeWarning, stacklevel=2)
            past_periods = 5000
        ramp_tab = _ramp_grid(step, knot_spacing_s / samples_per_knot,
            (past_periods + 2) * sample_count + 2 * samples_per_knot)   # one extra period for the tail estimate

        def R(idx):                                               # ramp response at grid index idx (0 for idx <= 0)
            idx = np.asarray(idx)
            return np.where(idx > 0, ramp_tab[np.clip(idx, 0, ramp_tab.size - 1)], 0.0)
        grid = np.arange(sample_count)
        hat_response = np.zeros(sample_count)
        for p in range(past_periods + 1):
            k = grid + p * sample_count
            hat_response += (R(k + samples_per_knot) - 2.0 * R(k) + R(k - samples_per_knot)) / knot_spacing_s
        wrap = grid > sample_count - samples_per_knot
        k = grid[wrap] - sample_count + samples_per_knot
        hat_response[wrap] += R(k) / knot_spacing_s
        tail = (R(grid + (past_periods + 1) * sample_count + samples_per_knot)
                - 2 * R(grid + (past_periods + 1) * sample_count)
                + R(grid + (past_periods + 1) * sample_count - samples_per_knot)) / knot_spacing_s
        info["truncation"] = f"{past_periods + 1} periods (settle {settle_s:.3g} s); last term max {np.max(np.abs(tail)):.3g} K/W"
    # each knot contributes the same periodic response shifted to its knot time.
    rows = np.arange(sample_count)[:, None]
    cols = np.arange(knot_count)[None, :]
    response_matrix = hat_response[(rows - cols * samples_per_knot) % sample_count]
    return response_matrix, info


# map one-shot knot powers in W to temperature rise in K from rest.
# start at zero power.
# place knots at D through n*D, where D is horizon/n.
# evaluate at `n_knots*oversample` positive fit times.
# use exact Foster basis responses or numerically integrated callable responses.
def transient_response_matrix(resp, horizon_s: float, n_knots: int, oversample: int = 4) -> np.ndarray:
    resp = _as_response(resp)
    knot_count = int(n_knots)
    samples_per_knot = int(oversample)                                       # collocation points per knot
    knot_spacing_s = float(horizon_s) / knot_count                                      # knot spacing, s
    sample_count = knot_count * samples_per_knot
    lag = np.arange(-knot_count * samples_per_knot,
        sample_count + 1)                            # (i - j*n_sub) in grid steps
    if isinstance(resp, FosterResponse):
        hat_response = _foster_hat_response(resp, lag * (knot_spacing_s / samples_per_knot), knot_spacing_s)
    else:
        ramp_tab = _ramp_grid(resp, knot_spacing_s / samples_per_knot, sample_count + 2 * samples_per_knot)
        k = lag
        def R(idx):                                               # ramp response at grid index idx (0 for idx <= 0)
            return np.where(idx > 0, ramp_tab[np.clip(idx, 0, ramp_tab.size - 1)], 0.0)
        hat_response = (R(k + samples_per_knot) - 2.0 * R(k) + R(k - samples_per_knot)) / knot_spacing_s
    rows = np.arange(1, sample_count + 1)[:, None]
    cols = np.arange(1, knot_count + 1)[None, :]
    return hat_response[rows - cols * samples_per_knot + knot_count * samples_per_knot]


# time (s) after which the step response g changes by <= 1e-9 of its largest value between t and 2 t.
def _estimate_settle_time(step: Callable, period: float) -> float:
    t = period * 2.0 ** np.arange(0, 40)
    g = np.asarray(step(t), dtype=np.float64)
    scale = max(float(np.max(np.abs(g))), 1e-300)
    for i in range(len(t) - 1):
        if abs(g[i + 1] - g[i]) <= 1e-9 * scale:
            return float(t[i])
    warnings.warn("step response did not settle within 2**39 periods", RuntimeWarning, stacklevel=3)
    return float(t[-1])


# build the difference matrix used to penalize rough knot powers.
# order zero penalizes power itself.
# higher orders penalize successive finite differences.
# wrap differences around the endpoints for a periodic target.
def _difference_operator(n: int, order: int, periodic: bool) -> np.ndarray:
    if order == 0:
        return np.eye(n)
    op = np.eye(n)
    for _ in range(order):
        if periodic:
            op = np.roll(np.eye(n), 1, axis=1) @ op - op
        else:
            op = (np.eye(op.shape[0])[1:] - np.eye(op.shape[0])[:-1]) @ op if op.shape[0] > 1 else op
    return op


# calibration

# fitted knot powers and fit diagnostics for each world.
# `power_w` has shape `(B, n_knots)`.
# residuals are measured at the fit times in K, and also m for resonance targets.
# `target_rms_k` gives a scale for comparison.
# `offset_k` is an optional fitted constant temperature shift.
# `lower_bound_fraction` counts knots at zero power.
# a large fraction can indicate a target that asks the heater to cool.
# `record` stores the fit, response assumptions, and target interpretation with calibrated provenance in the scenario.
@dataclass(frozen=True, eq=False)
class CalibratedWaveform:
    t_knots_s: np.ndarray
    power_w: np.ndarray
    period_s: float | None
    residual_rms_k: np.ndarray
    residual_max_k: np.ndarray
    target_rms_k: np.ndarray
    residual_rms_m: np.ndarray | None
    residual_max_m: np.ndarray | None
    offset_k: np.ndarray | None
    lower_bound_fraction: np.ndarray
    units: str
    reg: float
    reg_order: int
    oversample: int
    response_info: tuple
    target_info: Mapping[str, Any]
    model_info: Mapping[str, Any]
    provenance: str = "calibrated"

    # number of knots of the power waveform.
    @property
    def n_knots(self) -> int:
        return int(self.t_knots_s.size)

    # largest knot power of each world, W (B,).
    @property
    def peak_power_w(self) -> np.ndarray:
        return np.max(self.power_w, axis=1)

    # time-mean power of each world, W (B,) — over one period, or over [0, horizon] for a one-shot waveform.
    # Periodic — the knots are uniform and wrap around, so the time mean is the knot mean.
    # one-shot — the power
    # starts from 0 W at t = 0 (knots at D, ..., n D), so the trapezoid rule gives
    # (p_1 + ... + p_(n-1) + p_n / 2) / n.
    @property
    def mean_power_w(self) -> np.ndarray:
        if self.period_s is not None:
            return np.mean(self.power_w, axis=1)
        n = self.power_w.shape[1]
        return (np.sum(self.power_w[:, :-1], axis=1) + 0.5 * self.power_w[:, -1]) / n

    # power (W) of world b at times t_s (s) — linear between knots.
    # periodic, or held after the last knot.
    # a one-shot waveform starts from 0 W at t = 0.
    def power_at(self, t_s, b: int = 0) -> np.ndarray:
        times_s = np.asarray(t_s, dtype=np.float64)
        knot_times_s = self.t_knots_s
        power_w = self.power_w[b]
        if self.period_s is not None:
            return np.interp(np.mod(times_s, self.period_s), np.append(knot_times_s, self.period_s),
                np.append(power_w, power_w[0]))
        return np.interp(times_s, np.concatenate([[0.0], knot_times_s]), np.concatenate([[0.0], power_w]))

    # return the serializable fit record used by the scenario.
    # provenance, source, and note text enter its fingerprint and saved convergence certificates.
    # retain that text when changing comments or local names.
    def record(self) -> dict:
        # retain this note because it is included in the scenario fingerprint.
        return {
            "provenance": self.provenance, "source": "mrm.scenarios.calibrate.calibrate_aggressor_power",
            "note": f"calibrated to the {self.units} target (07 P1-4); residual rms "
                    f"{np.array2string(self.residual_rms_k, precision=3)} K",
            "residual_rms_k": self.residual_rms_k.tolist(), "residual_max_k": self.residual_max_k.tolist(),
            "residual_rms_m": None if self.residual_rms_m is None else self.residual_rms_m.tolist(),
            "residual_max_m": None if self.residual_max_m is None else self.residual_max_m.tolist(),
            "offset_k": None if self.offset_k is None else self.offset_k.tolist(),
            "lower_bound_fraction": self.lower_bound_fraction.tolist(),
            "peak_power_w": self.peak_power_w.tolist(), "mean_power_w": self.mean_power_w.tolist(),
            "reg": self.reg, "reg_order": self.reg_order, "n_knots": self.n_knots, "oversample": self.oversample,
            "assumed_thermal_response": list(self.response_info), "target": dict(self.target_info),
            "model": dict(self.model_info),
        }


# `v` as (nb,) floats — a scalar is repeated for every world, an array must have one value per world.
def _per_world(v, nb: int, name: str) -> np.ndarray:
    values = np.atleast_1d(np.asarray(v, dtype=np.float64))
    if values.size == 1:
        return np.full(nb, float(values[0]))
    if values.size != nb:
        raise ValueError(f"{name} has {values.size} values but there are {nb} worlds")
    return values


# fit nonnegative piecewise-linear power for one target across worlds.
# `response` is one thermal step response in K/W or a sequence, one per world.
# accept Foster parameters or a callable response.
# periodic targets fit steady state.
# one-shot targets start from rest over the stated horizon.
# resonance targets need the model sensitivity s0, beta, and reference temperature.
# these may be scalars or per-world vectors.
# `ring_t0_k` gives the aggressor-off ring temperature and defaults to the target base.
# `n_knots` sets power resolution.
# `oversample` sets fit points per knot.
# `reg` scales a Tikhonov penalty by the response matrix norm.
# `reg_order` selects which power difference is penalized.
# minimize the sum of squared fit residuals and squared weighted differences under `0 <= power <= p_max_w`.
# `fit_offset` adds an unbounded constant temperature shift.
# it represents a base-temperature change, not extra heater power.
# `settle_s` controls callable response history.
# `response_info` supplies optional provenance records.
# return knot powers, residuals, and all model assumptions.
def calibrate_aggressor_power(response, target: AggressorTarget, *, s0_m_per_k=None, beta_per_k=0.0,
                              t_ref_k=None, ring_t0_k=None, n_knots: int = 256, oversample: int = 4,
                              reg: float = 1e-4, reg_order: int = 1, p_max_w: float | None = None,
                              fit_offset: bool = False, settle_s: float | None = None,
                              response_info: Sequence[Mapping] | Mapping | None = None) -> CalibratedWaveform:
    responses = list(response) if isinstance(response, (list, tuple)) else [response]
    responses = [_as_response(r) for r in responses]
    n_worlds = len(responses)
    if response_info is None:
        response_records = tuple(r.describe() if isinstance(r, FosterResponse) else {"form": "callable step response",
                                                                          "repr": repr(r)} for r in responses)
    else:
        response_records = (tuple(response_info) if not isinstance(response_info, Mapping)
                 else (dict(response_info),) * n_worlds)
    # knots (power) and collocation times (where the fit is checked), s
    periodic = target.period_s is not None
    knot_count = int(n_knots)
    samples_per_knot = int(oversample)                                       # collocation points per knot
    if knot_count < 4 or samples_per_knot < 1:
        raise ValueError("n_knots must be >= 4 and oversample >= 1")
    if periodic:                                                  # knots at 0, D, ..., (n-1) D over one period
        period_s = float(target.period_s)
        knot_spacing_s = period_s / knot_count
        fit_times_s = np.arange(knot_count * samples_per_knot) * (knot_spacing_s / samples_per_knot)
        knot_times_s = np.arange(knot_count) * knot_spacing_s
    else:                                                         # knots at D, ..., n D - the power is 0 at t = 0
        horizon = float(target.horizon_s)
        knot_spacing_s = horizon / knot_count
        fit_times_s = np.arange(1, knot_count * samples_per_knot + 1) * (knot_spacing_s / samples_per_knot)
        knot_times_s = np.arange(1, knot_count + 1) * knot_spacing_s
    # the model's dlambda/dT and the ring temperature with the aggressor off, one value per world
    s0 = None if s0_m_per_k is None else _per_world(s0_m_per_k, n_worlds, "s0_m_per_k")
    beta = _per_world(beta_per_k, n_worlds, "beta_per_k")
    reference_k = None if t_ref_k is None else _per_world(t_ref_k, n_worlds, "t_ref_k")
    starting_temp_k = _per_world(target.t_base_k if ring_t0_k is None else ring_t0_k, n_worlds, "ring_t0_k")
    if target.units == "resonance" and s0 is None:
        raise ValueError("a resonance target needs the model's s0_m_per_k (its dlambda/dT is applied once, to the "
                         "target)")
    diff_op = _difference_operator(knot_count, int(reg_order), periodic)
    # outputs, one row or value per world
    powers = np.zeros((n_worlds, knot_count))
    res_rms = np.zeros(n_worlds)
    res_max = np.zeros(n_worlds)
    target_rms = np.zeros(n_worlds)
    res_rms_m = np.zeros(n_worlds) if target.units == "resonance" else None
    res_max_m = np.zeros(n_worlds) if target.units == "resonance" else None
    offsets = np.zeros(n_worlds) if fit_offset else None
    zero_power_fraction = np.zeros(n_worlds)
    cache: dict[int, np.ndarray] = {}                             # response matrix per distinct response object
    for b, resp in enumerate(responses):
        key = id(resp)
        if key not in cache:
            if periodic:
                response_matrix, _info = periodic_response_matrix(resp, period_s, knot_count, samples_per_knot,
                    settle_s=settle_s)
            else:
                response_matrix = transient_response_matrix(resp, horizon, knot_count, samples_per_knot)
            cache[key] = response_matrix
        response_matrix = cache[key]
        target_rise = target.ring_rise_k(fit_times_s, s0_m_per_k=None if s0 is None else s0[b],
                                         beta_per_k=float(beta[b]),
                                             t_ref_k=None if reference_k is None else float(reference_k[b]),
                                         ring_t0_k=float(starting_temp_k[b]))                       # K at t_coll
        # Tikhonov-regularized least squares with bounds 0 <= p <= p_max (an optional offset column is unbounded)
        regularization_scale = float(reg) * float(np.linalg.norm(response_matrix, 2))
        fit_matrix = response_matrix
        penalty_matrix = diff_op
        lower_bounds = np.zeros(knot_count)
        upper_bounds = np.full(knot_count, np.inf if p_max_w is None else float(p_max_w))
        if fit_offset:
            fit_matrix = np.hstack([response_matrix, np.ones((response_matrix.shape[0], 1))])
            penalty_matrix = np.hstack([diff_op, np.zeros((diff_op.shape[0], 1))])
            lower_bounds = np.append(lower_bounds, -np.inf)
            upper_bounds = np.append(upper_bounds, np.inf)
        lsq_matrix = np.vstack([fit_matrix, regularization_scale * penalty_matrix])
        target_vector = np.concatenate([target_rise, np.zeros(penalty_matrix.shape[0])])
        solution = lsq_linear(lsq_matrix, target_vector, bounds=(lower_bounds, upper_bounds), method="bvls",
            lsq_solver="exact", max_iter=50 * knot_count)
        if not solution.success:
            warnings.warn(f"aggressor calibration, world {b}: BVLS stopped before convergence ({solution.message}); "
                          f"the residual reported below is that of the unconverged power", RuntimeWarning,
                          stacklevel=2)
        # measure physical fit errors without including the smoothness penalty.
        solution_values = solution.x
        power = np.clip(solution_values[:knot_count], 0.0, None)
        powers[b] = power
        fitted_rise_k = response_matrix @ power + (solution_values[knot_count] if fit_offset else 0.0)
        residual_k = fitted_rise_k - target_rise
        res_rms[b] = float(np.sqrt(np.mean(residual_k ** 2)))
        res_max[b] = float(np.max(np.abs(residual_k)))
        target_rms[b] = float(np.sqrt(np.mean(target_rise ** 2)))
        zero_power_fraction[b] = float(np.mean(power <= 1e-12 * max(float(np.max(power)), 1e-300)))
        if fit_offset:
            offsets[b] = float(solution_values[knot_count])
        if target.units == "resonance":
            fitted_shift_m = rise_to_resonance_m(fitted_rise_k, s0_m_per_k=s0[b], beta_per_k=float(beta[b]),
                                      t_ref_k=None if reference_k is None else float(reference_k[b]),
                                          t_base_k=float(starting_temp_k[b]))
            target_shift_m = target.resonance_m(fit_times_s)
            res_rms_m[b] = float(np.sqrt(np.mean((fitted_shift_m - target_shift_m) ** 2)))
            res_max_m[b] = float(np.max(np.abs(fitted_shift_m - target_shift_m)))
    model = {"s0_m_per_k": None if s0 is None else s0.tolist(), "beta_per_k": beta.tolist(),
             "t_ref_k": None if reference_k is None else reference_k.tolist(), "ring_t0_k": starting_temp_k.tolist(),
             "dlambda_dt_applied": "once, in the target (resonance referencing)" if target.units == "resonance"
             else "not applied to the target (temperature referencing)"}
    return CalibratedWaveform(t_knots_s=knot_times_s, power_w=powers, period_s=target.period_s,
                              residual_rms_k=res_rms, residual_max_k=res_max, target_rms_k=target_rms,
                              residual_rms_m=res_rms_m, residual_max_m=res_max_m, offset_k=offsets,
                              lower_bound_fraction=zero_power_fraction, units=target.units, reg=float(reg),
                              reg_order=int(reg_order), oversample=samples_per_knot, response_info=response_records,
                              target_info=target.describe(), model_info=model)


# fit pending aggressors and return the updated scenario plus per-site fit records.
# `responses` maps source sites to a response or per-world response sequence.
# `model` gives sensitivity and starting temperature, shared or keyed by site.
# pass extra options to `calibrate_aggressor_power`.
# prepend the zero-power initial point for one-shot fits.
# report a fitted base offset but do not apply it to the scenario.
# warn when such an offset is nonzero.
def calibrate_scenario(scenario: "generators.Scenario", responses: Mapping[str, Any], *,
                       model: Mapping[str, Any] | None = None,
                       **kw) -> tuple["generators.Scenario", dict[str, CalibratedWaveform]]:
    model = dict(model or {})
    per_site = bool(model) and all(isinstance(v, Mapping) for v in model.values())
    out = {}
    calibrated_scenario = scenario
    for aggressor in scenario.aggressors:
        if not aggressor.helper_needs_calibration:
            continue
        if aggressor.site not in responses:
            raise generators.ScenarioError(f"no thermal response given for aggressor site {aggressor.site!r}")
        if per_site and aggressor.site not in model:
            raise generators.ScenarioError(f"model is given per site but has no entry for aggressor site {aggressor.site!r}")
        site_model = dict(model[aggressor.site]) if per_site else model
        waveform = calibrate_aggressor_power(responses[aggressor.site], aggressor.target, **site_model, **kw)
        if waveform.offset_k is not None and np.any(waveform.offset_k != 0.0):
            warnings.warn(f"aggressor {aggressor.site!r}: fitted offset {np.array2string(waveform.offset_k,
                precision=3)} K is not "
                          f"applied to the scenario; move the base temperature by it if it is meant", RuntimeWarning,
                          stacklevel=2)
        if waveform.period_s is not None:
            calibrated_scenario = calibrated_scenario.assembly_heater_waveform(aggressor.site, waveform.t_knots_s,
                waveform.power_w, period_s=waveform.period_s, record=waveform.record())
        else:
            # prepend the zero initial power before the first one-shot knot.
            t_knots = np.concatenate([[0.0], waveform.t_knots_s])
            power_w = np.concatenate([np.zeros((waveform.power_w.shape[0], 1)), waveform.power_w], axis=1)
            calibrated_scenario = calibrated_scenario.assembly_heater_waveform(aggressor.site, t_knots, power_w,
                period_s=None, record=waveform.record())
        out[aggressor.site] = waveform
    return calibrated_scenario, out


# independent check - exact first-order-hold simulation of a Foster response

# check knot-power response independently using exact first-order hold per pole.
# `u_w` contains power samples in W separated by h_s seconds.
# interpolate power linearly between samples.
# start pole states at x0, or zero.
# return the summed temperature rise at each sample and the final pole states.
def simulate_foster_foh(resp: FosterResponse, u_w: np.ndarray, h_s: float, x0=None) -> tuple[np.ndarray, np.ndarray]:

    tau = resp.taus_s
    r = resp.res_k_per_w
    y = h_s / tau
    a = np.exp(-y)
    one_minus_decay = -np.expm1(-y)
    b1 = 1.0 - one_minus_decay / y
    b0 = one_minus_decay / y - a
    x = np.zeros_like(tau) if x0 is None else np.array(x0, dtype=np.float64)
    power_w = np.asarray(u_w, dtype=np.float64)
    rise_k = np.zeros(power_w.size)
    rise_k[0] = x.sum()
    for k in range(power_w.size - 1):
        x = a * x + r * (b0 * power_w[k] + b1 * power_w[k + 1])
        rise_k[k + 1] = x.sum()
    return rise_k, x
