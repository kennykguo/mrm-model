# run a ring's electrical and optical waveform, then measure its eye and bandwidth.
# `simulate` connects cyclic bits to NRZ source levels, the Gaussian driver, the nonlinear junction RC network, voltage-dependent optical rates, and the CW/CCW ring fields.
# discard the warm-up and retain [0, n_bits T).
# `eye_metrics` measures one port.
# `eo_bandwidth` measures small-signal response.
# fold samples by their originating bit over phases [0, 2 UI) to allow delay.
# OMA is the largest absolute difference between the mean one and zero levels.
# refine its phase with a parabola and report levels and extinction ratio there.
# relOMA = OMA/P_in.
# polarity says which bit level is brighter.
# eye height instead uses the lowest bright sample minus the highest dark sample, at its own best phase.
# it is noise-free and can be negative for a closed eye.
# eye width is the phase interval where every bit stays on its correct side of the midpoint, capped at one UI.
# mean power averages the whole period.
# OMA converges quadratically with phase spacing.
# min/max eye height has kinks and converges only to first order.
# the LUT uses the same OMA definition.
# EO response multiplies electrical V_j/V_src by optical power response per volt of junction voltage.
# the 3 dB bandwidth is its first half-power crossing relative to DC.
# peaking is the largest gain before that crossing.
# see docs/research/03_mrm_compact_models.md for the waveform and response equations.
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from numba import njit

from mrm.waveform.driver import DriverJunction, JunctionRun
from mrm.waveform.tcmt_time import RingTCMT, port_powers, solver_voltage_driven_ring_fields

__all__ = ["WaveformResult", "EyeMetrics", "simulate", "eye_metrics", "eo_response", "eo_bandwidth",
           "bandwidth_3db"]


# eye of one port (module comments).
# Powers in W (or in the unit of the given waveform), times in s.
# p1, p0 — the levels at the OMA phase.
# oma = |p1 - p0|.
# er_db — extinction ratio (dB).
# eye_height — the noise-free inner eye opening at its own best phase (negative when the eye is closed).
# eye_width_s and eye_width_ui (UI).
# phase_s — the OMA sampling phase (s).
# mean — the time-average power.
# polarity — +1 if the ones are the brighter
# level, else -1.
# rel_oma = OMA/P_in (set by WaveformResult.eye).
@dataclass
class EyeMetrics:

    p1: float
    p0: float
    oma: float
    er_db: float
    eye_height: float
    eye_width_s: float
    eye_width_ui: float
    phase_s: float
    mean: float
    polarity: int
    rel_oma: float = float("nan")


# one waveform run over the recorded window [0, n_bits T) (n_bits S samples, sample i at i T/S).
# v_src, v_j (V).
# powers — the port powers (W) of tcmt_time.port_powers.
# static — the two-level static references {port — {"p1" — P(V_hi), "p0" — P(V_lo), "mean" — p1_emp P(V_hi) + (1 - p1_emp) P(V_lo)}}, with p1_emp the mark density of the pattern.
# levels — (V_lo, V_hi, flags).
# x_levels — (x0, x1) = 2 Delta/kappa at the two static levels.
@dataclass
class WaveformResult:

    t_s: np.ndarray
    v_src: np.ndarray
    v_j: np.ndarray
    bits: np.ndarray
    t_bit_s: float
    samples_per_bit: int
    p_in_w: float
    powers: dict
    static: dict
    levels: tuple
    x_levels: tuple
    meta: dict = field(default_factory=dict)

    # time-average power of a port over the period (W).
    def mean(
        self: WaveformResult,
        port: str,
    ) -> float:
        return float(np.mean(self.powers[port]))

    # time-domain mean / two-level static mean — the correction factor that the data-modulation LUT tabulates.
    def mean_correction(
        self: WaveformResult,
        port: str,
    ) -> float:
        return self.mean(port) / self.static[port]["mean"]

    # eye metrics of a port (`eye_metrics`), with rel_oma = OMA/P_in.
    def eye(
        self: WaveformResult,
        port: str = "thru",
    ) -> EyeMetrics:
        metrics = eye_metrics(self.powers[port], self.bits, self.samples_per_bit, self.t_bit_s)
        metrics.rel_oma = metrics.oma / self.p_in_w
        return metrics


# end-to-end run
# run the driver + junction + TCMT chain on the cyclic pattern `bits` at `bitrate_hz` (module comments).
# v_bias (V, reverse) and swing_vpp (V) give the NRZ levels (level_mode 0 centered, 1 one-sided).
# p_in_w is the power at the ring's input port (W. the TCMT is linear in it).
# samples_per_bit S sets the optical step T/S and the half-step electrical grid.
# a precomputed `junction` run (same pattern and grid) may be passed.
def simulate(
    ring: RingTCMT,
    drv: DriverJunction,
    bits,
    bitrate_hz: float,
    *,
    v_bias: float,
    swing_vpp: float,
    level_mode: int = 0,
    samples_per_bit: int = 64,
    p_in_w: float = 1e-3,
    n_warm_bits: int | None = None,
    junction: JunctionRun | None = None,
) -> WaveformResult:
    bits = np.ascontiguousarray(np.asarray(bits, dtype=np.uint8))
    t_bit = 1.0 / float(bitrate_hz)
    v_lo, v_hi, flags = drv.levels(v_bias, swing_vpp, level_mode)
    if junction is not None:
        # the static references below use (v_lo, v_hi) of this call - the run must be of the same pattern and drive
        jun_levels = getattr(junction, "levels", None)
        if (junction.bits.shape != bits.shape or np.any(junction.bits != bits)
                or not math.isclose(junction.t_bit_s, t_bit, rel_tol=1e-12)
                or (jun_levels is not None and not np.allclose(jun_levels, (v_lo, v_hi), rtol=0.0, atol=1e-12))):
            raise ValueError("the junction run was computed for another pattern, bit rate or NRZ levels")
    junction_run = junction if junction is not None else drv.run(bits, t_bit, samples_per_bit, v_lo, v_hi,
                                                         n_warm_bits=n_warm_bits)
    samples = junction_run.samples_per_bit
    n_bits = bits.size
    step_s = t_bit / samples                                    # optical step (s)
    n_steps = (junction_run.v_j.size - 1) // 2
    a1 = np.empty(n_steps + 1, complex)
    a2 = np.empty(n_steps + 1, complex)
    work_delta = np.empty(junction_run.v_j.size)
    work_kappa_i = np.empty(junction_run.v_j.size)
    s_in = complex(math.sqrt(p_in_w))
    solver_voltage_driven_ring_fields(step_s, s_in, ring.kappa_e, ring.kappa_d, ring.g, np.ascontiguousarray(junction_run.v_j),
        ring.v_grid,
                       ring.delta_tab, ring.kappa_i_tab, a1, a2, work_delta, work_kappa_i)
    record_start = junction_run.n_warm_bits * samples
    window = slice(record_start, record_start + n_bits * samples)                   # the recorded window [0, n_bits T) on the optical grid
    v_j = junction_run.v_j[::2][window]
    powers = port_powers(a1[window], a2[window], s_in, work_kappa_i[::2][window], ring.kappa_e, ring.kappa_d,
                         ring.eta(v_j))
    p1 = float(bits.mean())
    steady_hi = ring.steady(v_hi, p_in_w)
    steady_lo = ring.steady(v_lo, p_in_w)
    static = {k: {"p1": float(steady_hi[k][0]), "p0": float(steady_lo[k][0]),
                  "mean": p1 * float(steady_hi[k][0]) + (1.0 - p1) * float(steady_lo[k][0])} for k in steady_hi}
    x_levels = (float(ring.x(v_lo)), float(ring.x(v_hi)))
    return WaveformResult(junction_run.t_s[::2][window], junction_run.v_src[::2][window], v_j, bits, t_bit, samples,
        float(p_in_w), powers,
                          static, (v_lo, v_hi, flags), x_levels,
                          meta={"rise_time_s": drv.rise_time_s, "r_drv_ohm": drv.r_drv_ohm, "c_pad_f": drv.c_pad_f,
                                "n_warm_bits": junction_run.n_warm_bits, "v_bias": float(v_bias),
                                "swing_vpp": float(swing_vpp), "level_mode": int(level_mode)})


# eye metrics
# noise-free eye of the cyclic waveform p (n_bits S samples, sample k S + j in bit k) (module comments).
def eye_metrics(
    p,
    bits,
    samples_per_bit: int,
    t_bit_s: float = 1.0,
) -> EyeMetrics:
    p = np.asarray(p, dtype=float)
    bits = np.asarray(bits).astype(bool)
    samples = int(samples_per_bit)
    n_bits = bits.size
    if p.size != n_bits * samples:
        raise ValueError("p must have n_bits * samples_per_bit samples")
    if bits.all() or not bits.any():
        raise ValueError("the pattern needs both ones and zeros")
    phases = np.arange(2 * samples)
    idx = (np.arange(n_bits)[:, None] * samples + phases[None,
        :]) % (n_bits * samples)      # (n, 2S) - sample of bit k at phase j
    folded = p[idx]
    ones, zeros = folded[bits], folded[~bits]
    mean1, mean0 = ones.mean(axis=0), zeros.mean(axis=0)
    j_pol = int(np.argmax(np.abs(mean1 - mean0)))
    polarity = 1 if mean1[j_pol] >= mean0[j_pol] else -1
    if polarity > 0:
        height = ones.min(axis=0) - zeros.max(axis=0)
    else:
        height = zeros.min(axis=0) - ones.max(axis=0)
    # best phase (sample index + fractional offset) of the eye height and of the OMA
    j_height, d_height, height_best = _helper_best_phase(np.ascontiguousarray(height, dtype=float))
    j_oma, d_oma, _ = _helper_best_phase(np.ascontiguousarray(np.abs(mean1 - mean0), dtype=float))
    phase_oma = j_oma + d_oma
    p1 = float(_helper_at_phase(mean1, j_oma, d_oma))
    p0 = float(_helper_at_phase(mean0, j_oma, d_oma))
    mid_level = 0.5 * (float(_helper_at_phase(mean1, j_height, d_height))
                       + float(_helper_at_phase(mean0, j_height, d_height)))
    if polarity > 0:
        margin = np.minimum(ones.min(axis=0) - mid_level, mid_level - zeros.max(axis=0))
    else:
        margin = np.minimum(zeros.min(axis=0) - mid_level, mid_level - ones.max(axis=0))
    if margin[j_height] <= 0:
        width = 0.0
    else:
        lo = j_height
        while lo > 0 and margin[lo - 1] > 0:
            lo -= 1
        hi = j_height
        while hi < 2 * samples - 1 and margin[hi + 1] > 0:
            hi += 1
        left = lo - (margin[lo] / (margin[lo] - margin[lo - 1]) if lo > 0 else 0.0)
        right = hi + (margin[hi] / (margin[hi] - margin[hi + 1]) if hi < 2 * samples - 1 else 0.0)
        width = min(float(right - left) / samples, 1.0)
    hi_level, lo_level = max(p1, p0), min(p1, p0)
    extinction_db = 10.0 * math.log10(hi_level / lo_level) if lo_level > 0 else float("inf")
    return EyeMetrics(p1, p0, abs(p1 - p0), extinction_db, float(height_best), width * t_bit_s, width,
        phase_oma * t_bit_s / samples,
                      float(p.mean()), polarity)


# (j_best, d, peak) of a function sampled over the phases (one value per sample).
# j_best is the discrete maximum, d in (-1/2, 1/2) (samples) the offset of the vertex of the parabola through values[j_best - 1 .. j_best + 1], and peak the parabola's value there.
# d = 0 and peak = values[j_best] when the maximum is at the end of the window, when the parabola does not open downward, or when the vertex leaves the half-sample interval.
@njit(cache=True)
def _helper_best_phase(
    values: np.ndarray,
) -> tuple[
    int,
    float,
    float,
]:
    n_phase = values.shape[0]
    j_best = 0
    for j in range(1, n_phase):
        if values[j] > values[j_best]:
            j_best = j
    v0 = values[j_best]
    d = 0.0
    peak = v0
    if 0 < j_best < n_phase - 1:
        v_minus = values[j_best - 1]
        v_plus = values[j_best + 1]
        curvature = v_minus - 2.0 * v0 + v_plus              # second difference - < 0 when the parabola opens downward
        if curvature < 0.0:
            vertex_offset = 0.5 * (v_minus - v_plus) / curvature
            if -0.5 < vertex_offset < 0.5:
                d = vertex_offset
                peak = v0 - 0.125 * (v_minus - v_plus) * (v_minus - v_plus) / curvature
    return (
        j_best,
        d,
        peak,
    )


# y at the fractional phase j_best + d, by the quadratic through y[j_best - 1 .. j_best + 1] (|d| < 1/2).
# so the difference of two such interpolants at the vertex of `_helper_best_phase` equals the vertex value.
@njit(cache=True)
def _helper_at_phase(
    y: np.ndarray,
    j_best: int,
    d: float,
) -> float:
    if d == 0.0:
        return y[j_best]
    y_minus = y[j_best - 1]
    y0 = y[j_best]
    y_plus = y[j_best + 1]
    return y0 + 0.5 * d * (y_plus - y_minus) + 0.5 * d * d * (y_plus - 2.0 * y0 + y_minus)


# small-signal EO
# small-signal EO response at the reverse bias v_bias (V) and the frequencies f_hz (Hz) (module comments).
# in W per V of driver source voltage, or per V of junction voltage when drv is None.
def eo_response(
    ring: RingTCMT,
    drv: DriverJunction | None,
    v_bias: float,
    f_hz,
    *,
    port: str = "through",
    p_in_w: float = 1e-3,
    include_driver: bool = False,
    loss_modulation: bool = True,
):
    response = ring.optical_response(v_bias, f_hz, port=port, p_in_w=p_in_w, loss_modulation=loss_modulation)
    if drv is not None:
        response = response * drv.h_electrical(v_bias, f_hz, include_driver=include_driver)
    return response


# (f_3dB (Hz), peaking (dB)) from a sampled response h(f) on an increasing grid that starts near DC.
# f_3dB is the first crossing of |h/h[0]|^2 = 1/2 (linear interpolation in |h|^2).
# the peaking is the largest
# 20 log10 |h/h[0]| before it.
# returns (nan, nan) when h[0] = 0, and inf for f_3dB if the response never drops below 1/2.
def bandwidth_3db(
    f_hz,
    h,
) -> tuple[
    float,
    float,
]:
    frequencies = np.asarray(f_hz, dtype=float)
    power = np.abs(np.asarray(h)) ** 2
    if power[0] == 0:
        return (
            float("nan"),
            float("nan"),
        )
    relative_power = power / power[0]
    below = np.nonzero(relative_power < 0.5)[0]
    if below.size == 0:
        return (
            float("inf"),
            float(10 * np.log10(relative_power.max())),
        )
    i = int(below[0])
    crossing_hz = frequencies[i - 1] + (0.5 - relative_power[i - 1]) * (frequencies[i] - frequencies[i - 1]) / (relative_power[i] - relative_power[i - 1])
    return (
        float(crossing_hz),
        float(10 * np.log10(max(relative_power[:i].max(), 1.0))),
    )


# 3 dB bandwidth and peaking of the small-signal EO response at v_bias (V) (module comments), refined by brentq.
# returns {"f3db_hz", "peaking_db", "f_hz", "h_rel" (complex h/h(f->0)), "x_bias", "fwhm_hz", "rc_pole_hz"}.
# f3db_hz and peaking_db are nan (and h_rel nan) when the DC response vanishes (x = 0 without loss modulation).
def eo_bandwidth(
    ring: RingTCMT,
    drv: DriverJunction | None,
    v_bias: float,
    *,
    port: str = "through",
    include_driver: bool = False,
    loss_modulation: bool = True,
    f_max_hz: float | None = None,
    n: int = 4001,
) -> dict:
    from scipy.optimize import brentq

    linewidth_hz = float(ring.fwhm_hz(v_bias))
    if f_max_hz is None:
        f_max_hz = 8.0 * linewidth_hz
    frequencies = np.linspace(f_max_hz / n * 1e-3, f_max_hz, n)

    def resp(ff):
        return eo_response(ring, drv, v_bias, ff, port=port, include_driver=include_driver,
                           loss_modulation=loss_modulation)

    h0 = resp(np.array([1e3]))[0]
    # Natural scale of the response (W/V at the 1 mW of eo_response) - P_in |dDelta/dV, dkappa_i/dV| / kappa.
    # a DC gain below 1e-9 of it leaves no 3 dB point to define.
    # That happens with the laser on resonance and no loss modulation - pure index modulation then gives no first-order intensity modulation (section 5.6).
    scale = 1e-3 * (abs(ring.ddelta_dv(v_bias)) + (abs(ring.dkappa_i_dv(v_bias)) if loss_modulation else 0.0)) \
        / float(ring.kappa(v_bias))
    if not abs(h0) > 1e-9 * scale:
        nan = float("nan")
        return {"f3db_hz": nan, "peaking_db": nan, "f_hz": frequencies, "h_rel": np.full(frequencies.shape,
            complex(nan, nan)),
                "x_bias": float(ring.x(v_bias)), "fwhm_hz": linewidth_hz,
                "rc_pole_hz": drv.rc_pole_hz(v_bias) if drv is not None else float("inf")}
    h_rel = resp(frequencies) / h0
    bandwidth_hz, peak_db = bandwidth_3db(np.concatenate([[1e3], frequencies]), np.concatenate([[1.0 + 0j], h_rel]))
    if np.isfinite(bandwidth_hz):
        half_power_gap = lambda x: abs(resp(np.array([x]))[0] / h0) ** 2 - 0.5  # noqa: E731
        i = int(np.searchsorted(frequencies, bandwidth_hz))
        lo = frequencies[max(i - 1, 0)] if i > 0 else 1e3
        hi = frequencies[min(i, n - 1)]
        if half_power_gap(lo) > 0 > half_power_gap(hi):
            bandwidth_hz = float(brentq(half_power_gap, lo, hi, xtol=1e-3 * linewidth_hz * 1e-6, rtol=1e-12))
    return {"f3db_hz": bandwidth_hz, "peaking_db": peak_db, "f_hz": frequencies, "h_rel": h_rel,
        "x_bias": float(ring.x(v_bias)),
            "fwhm_hz": linewidth_hz, "rc_pole_hz": drv.rc_pole_hz(v_bias) if drv is not None else float("inf")}
