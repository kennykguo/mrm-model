# run a ring's electrical and optical waveform, then measure its eye and bandwidth.
# `solver_ring_waveform` connects cyclic bits to NRZ source levels, the Gaussian driver, the nonlinear junction RC network, voltage-dependent optical rates, and the CW/CCW ring fields.
# discard the warm-up and retain [0, n_bits T).
# `physics_eye_metrics` measures one port.
# `physics_eo_bandwidth` measures small-signal response.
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
from collections.abc import Callable
from dataclasses import dataclass, field
from functools import partial

import numpy as np
from numba import njit
from numpy.typing import ArrayLike

from mrm.waveform.driver import DriverJunction, JunctionRun
from mrm.waveform.tcmt_time import RingTCMT, physics_port_powers, solver_voltage_driven_ring_fields

__all__ = ["WaveformResult", "EyeMetrics", "solver_ring_waveform", "physics_eye_metrics", "physics_eo_response", "physics_eo_bandwidth",
           "physics_bandwidth_3db"]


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
# rel_oma = OMA/P_in (set by WaveformResult.physics_port_eye).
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
# powers — the port powers (W) of tcmt_time.physics_port_powers.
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
    def physics_mean_power(
        self: WaveformResult,  # self = result (mixed units) - recorded waveform run with its port powers - type WaveformResult
        port: str,  # port = port (1) - key of a trace from physics_port_powers, such as "thru" or "drop" - type str scalar
    ) -> float:  # return = P_mean (W) - time-average of the port trace over the recorded window - type float scalar
        # The samples are equally spaced, so each contributes the same duration to the window average.
        return float(np.mean(self.powers[port]))

    # time-domain mean / two-level static mean — the correction factor that the data-modulation LUT tabulates.
    def physics_mean_correction(
        self: WaveformResult,  # self = result (mixed units) - recorded waveform run with its static references - type WaveformResult
        port: str,  # port = port (1) - key of a trace from physics_port_powers, such as "thru" or "drop" - type str scalar
    ) -> float:  # return = c (1) - time-domain mean divided by the two-level static mean - type float scalar
        # the static mean is p1_emp P(V_hi) + (1 - p1_emp) P(V_lo) for the same pattern.
        return self.physics_mean_power(port) / self.static[port]["mean"]

    # eye metrics of a port (`physics_eye_metrics`), with rel_oma = OMA/P_in.
    def physics_port_eye(
        self: WaveformResult,  # self = result (mixed units) - recorded waveform run with its port powers - type WaveformResult
        port: str = "thru",  # port = port (1) - key of a trace from physics_port_powers, such as "thru" or "drop" - type str scalar
    ) -> EyeMetrics:  # return = eye (mixed units) - eye of the port with rel_oma set - type EyeMetrics
        metrics = physics_eye_metrics(self.powers[port], self.bits, self.samples_per_bit, self.t_bit_s)
        # relOMA = OMA/P_in normalizes the modulation amplitude by the input power.
        metrics.rel_oma = metrics.oma / self.p_in_w
        return metrics


# end-to-end run
# run the driver + junction + TCMT chain on the cyclic pattern `bits` at `bitrate_hz` (module comments).
# v_bias (V, reverse) and swing_vpp (V) give the NRZ levels (level_mode 0 centered, 1 one-sided).
# p_in_w is the power at the ring's input port (W. the TCMT is linear in it).
# samples_per_bit S sets the optical step T/S and the half-step electrical grid.
# a precomputed `junction` run (same pattern and grid) may be passed.
def solver_ring_waveform(
    ring: RingTCMT,  # ring = ring (mixed units) - constant coupling rates and junction-voltage tables of one ring - type RingTCMT
    drv: DriverJunction,  # drv = driver (mixed units) - driver and junction network of the same ring - type DriverJunction
    bits: ArrayLike,  # bits = b_k (1) - cyclic bit pattern of zeros and ones - type ArrayLike of length n_bits
    bitrate_hz: float,  # bitrate_hz = 1/T (Hz) - bit rate - type float scalar
    *,
    v_bias: float,  # v_bias = V_bias (V) - reverse junction bias used to place the NRZ levels - type float scalar
    swing_vpp: float,  # swing_vpp = V_pp (V) - peak-to-peak drive swing - type float scalar
    level_mode: int = 0,  # level_mode = mode (1) - 0 centres the levels on the bias, 1 makes them one-sided - type int scalar
    samples_per_bit: int = 64,  # samples_per_bit = S (1) - optical steps per bit - type int scalar
    p_in_w: float = 1e-3,  # p_in_w = P_in (W) - optical power at the ring input port - type float scalar
    n_warm_bits: int | None = None,  # n_warm_bits = n_warm (1) - bits run before t = 0, or None for the DriverJunction.solver_junction_waveform default - type int scalar or None
    junction: JunctionRun | None = None,  # junction = run (mixed units) - precomputed junction run of the same pattern and drive, or None to integrate the driver here - type JunctionRun or None
) -> WaveformResult:  # return = result (mixed units) - recorded voltages, port powers and two-level static references - type WaveformResult
    bits = np.ascontiguousarray(np.asarray(bits, dtype=np.uint8))
    # T = 1/bitrate is the bit period (s).
    t_bit = 1.0 / float(bitrate_hz)
    v_lo, v_hi, flags = drv.physics_nrz_levels(v_bias, swing_vpp, level_mode)
    if junction is not None:
        # the static references below use (v_lo, v_hi) of this call - the run must be of the same pattern and drive
        jun_levels = getattr(junction, "levels", None)
        # reject a run whose pattern, bit period or stored levels differ from this call.
        if (junction.bits.shape != bits.shape or np.any(junction.bits != bits)
                or not math.isclose(junction.t_bit_s, t_bit, rel_tol=1e-12)
                or (jun_levels is not None and not np.allclose(jun_levels, (v_lo, v_hi), rtol=0.0, atol=1e-12))):
            raise ValueError("the junction run was computed for another pattern, bit rate or NRZ levels")
    # reuse the checked junction run, otherwise integrate the driver and junction network now.
    junction_run = junction if junction is not None else drv.solver_junction_waveform(bits, t_bit, samples_per_bit, v_lo, v_hi,
                                                         n_warm_bits=n_warm_bits)
    samples = junction_run.samples_per_bit
    n_bits = bits.size
    step_s = t_bit / samples                                    # optical step (s)
    # the junction voltage lies on the half-step grid, so 2K+1 samples give K optical steps.
    n_steps = (junction_run.v_j.size - 1) // 2
    a1 = np.empty(n_steps + 1, complex)
    a2 = np.empty(n_steps + 1, complex)
    # the work arrays receive Delta and kappa_i on the half-step grid.
    work_delta = np.empty(junction_run.v_j.size)
    work_kappa_i = np.empty(junction_run.v_j.size)
    # s_in = sqrt(P_in) is the input field amplitude in sqrt(W).
    s_in = complex(math.sqrt(p_in_w))
    solver_voltage_driven_ring_fields(step_s, s_in, ring.kappa_e, ring.kappa_d, ring.g, np.ascontiguousarray(junction_run.v_j),
        ring.v_grid,
                       ring.delta_tab, ring.kappa_i_tab, a1, a2, work_delta, work_kappa_i)
    # discard the warm-up bits and keep one pattern period.
    record_start = junction_run.n_warm_bits * samples
    window = slice(record_start, record_start + n_bits * samples)                   # the recorded window [0, n_bits T) on the optical grid
    # even half-step samples coincide with the optical grid points.
    v_j = junction_run.v_j[::2][window]
    powers = physics_port_powers(a1[window], a2[window], s_in, work_kappa_i[::2][window], ring.kappa_e, ring.kappa_d,
                         ring.physics_heat_fraction(v_j))
    # the static references weight the two steady levels by the pattern's mark density.
    p1 = float(bits.mean())
    steady_hi = ring.physics_steady_port_powers(v_hi, p_in_w)
    steady_lo = ring.physics_steady_port_powers(v_lo, p_in_w)
    static = {k: {"p1": float(steady_hi[k][0]), "p0": float(steady_lo[k][0]),
                  "mean": p1 * float(steady_hi[k][0]) + (1.0 - p1) * float(steady_lo[k][0])} for k in steady_hi}
    x_levels = (float(ring.physics_normalized_detuning(v_lo)), float(ring.physics_normalized_detuning(v_hi)))
    # the returned times and voltages use the same recorded optical grid as the powers.
    return WaveformResult(junction_run.t_s[::2][window], junction_run.v_src[::2][window], v_j, bits, t_bit, samples,
        float(p_in_w), powers,
                          static, (v_lo, v_hi, flags), x_levels,
                          meta={"rise_time_s": drv.rise_time_s, "r_drv_ohm": drv.r_drv_ohm, "c_pad_f": drv.c_pad_f,
                                "n_warm_bits": junction_run.n_warm_bits, "v_bias": float(v_bias),
                                "swing_vpp": float(swing_vpp), "level_mode": int(level_mode)})


# eye metrics
# noise-free eye of the cyclic waveform p (n_bits S samples, sample k S + j in bit k) (module comments).
def physics_eye_metrics(
    p: ArrayLike,  # p = P (W or trace units) - cyclic waveform with sample k S + j in bit k - type ArrayLike of length n_bits*S
    bits: ArrayLike,  # bits = b_k (1) - cyclic bit pattern of zeros and ones - type ArrayLike of length n_bits
    samples_per_bit: int,  # samples_per_bit = S (1) - waveform samples per bit - type int scalar
    t_bit_s: float = 1.0,  # t_bit_s = T (s) - bit period, with 1.0 reporting times in UI - type float scalar
) -> EyeMetrics:  # return = eye (mixed units) - levels, OMA, extinction ratio, eye height and width, phase and polarity - type EyeMetrics
    p = np.asarray(p, dtype=float)
    bits = np.asarray(bits).astype(bool)
    samples = int(samples_per_bit)
    n_bits = bits.size
    # the waveform must hold S samples for each bit of the pattern.
    if p.size != n_bits * samples:
        raise ValueError("p must have n_bits * samples_per_bit samples")
    # conditional level means need both ones and zeros.
    if bits.all() or not bits.any():
        raise ValueError("the pattern needs both ones and zeros")
    # fold samples by their originating bit over phases [0, 2 UI) to allow delay.
    phases = np.arange(2 * samples)
    idx = (np.arange(n_bits)[:, None] * samples + phases[None,
        :]) % (n_bits * samples)      # (n, 2S) - sample of bit k at phase j
    folded = p[idx]
    ones, zeros = folded[bits], folded[~bits]
    # mean1 and mean0 are the conditional means of ones and zeros at each phase.
    mean1, mean0 = ones.mean(axis=0), zeros.mean(axis=0)
    # polarity is read where the two level means differ most.
    j_pol = int(np.argmax(np.abs(mean1 - mean0)))
    # ones at least as bright as zeros give polarity +1.
    polarity = 1 if mean1[j_pol] >= mean0[j_pol] else -1
    # the brighter level forms the upper rail of the eye.
    if polarity > 0:
        # bright ones - eye height is the lowest one minus the highest zero at each phase.
        height = ones.min(axis=0) - zeros.max(axis=0)
    else:
        # dark ones - eye height is the lowest zero minus the highest one at each phase.
        height = zeros.min(axis=0) - ones.max(axis=0)
    # best phase (sample index + fractional offset) of the eye height and of the OMA
    j_height, d_height, height_best = _helper_best_phase(np.ascontiguousarray(height, dtype=float))
    # the OMA phase maximizes |mean1 - mean0|.
    j_oma, d_oma, _ = _helper_best_phase(np.ascontiguousarray(np.abs(mean1 - mean0), dtype=float))
    # phase_oma = j_oma + d_oma is the refined OMA phase in samples.
    phase_oma = j_oma + d_oma
    # the reported levels are the conditional means at the refined OMA phase.
    p1 = float(_helper_at_phase(mean1, j_oma, d_oma))
    p0 = float(_helper_at_phase(mean0, j_oma, d_oma))
    # the decision midpoint is the mean of the two level means at the eye-height phase.
    mid_level = 0.5 * (float(_helper_at_phase(mean1, j_height, d_height))
                       + float(_helper_at_phase(mean0, j_height, d_height)))
    # the brighter level must stay above the midpoint and the darker level below it.
    if polarity > 0:
        # bright ones - the margin is the closer of the lowest one and highest zero to the midpoint.
        margin = np.minimum(ones.min(axis=0) - mid_level, mid_level - zeros.max(axis=0))
    else:
        # dark ones - the margin is the closer of the lowest zero and highest one to the midpoint.
        margin = np.minimum(zeros.min(axis=0) - mid_level, mid_level - ones.max(axis=0))
    # a closed eye at its best phase has no width.
    if margin[j_height] <= 0:
        width = 0.0
    else:
        # an open eye extends from its best phase while every bit stays on its correct side.
        lo = j_height
        # step left while the previous phase keeps a positive margin.
        while lo > 0 and margin[lo - 1] > 0:
            lo -= 1  # move the left edge one phase earlier
        hi = j_height
        # step right while the next phase keeps a positive margin.
        while hi < 2 * samples - 1 and margin[hi + 1] > 0:
            hi += 1  # move the right edge one phase later
        # interpolate the zero crossing of the margin below lo unless the window starts there.
        left = lo - (margin[lo] / (margin[lo] - margin[lo - 1]) if lo > 0 else 0.0)
        # interpolate the zero crossing of the margin above hi unless the window ends there.
        right = hi + (margin[hi] / (margin[hi] - margin[hi + 1]) if hi < 2 * samples - 1 else 0.0)
        # the width in UI is capped at one UI.
        width = min(float(right - left) / samples, 1.0)
    # hi_level and lo_level are the brighter and darker reported levels.
    hi_level, lo_level = max(p1, p0), min(p1, p0)
    # extinction ratio in dB is infinite when the dark level is zero.
    extinction_db = 10.0 * math.log10(hi_level / lo_level) if lo_level > 0 else float("inf")
    # convert the width and the OMA phase from UI and samples to seconds.
    return EyeMetrics(p1, p0, abs(p1 - p0), extinction_db, float(height_best), width * t_bit_s, width,
        phase_oma * t_bit_s / samples,
                      float(p.mean()), polarity)


# (j_best, d, peak) of a function sampled over the phases (one value per sample).
# j_best is the discrete maximum, d in (-1/2, 1/2) (samples) the offset of the vertex of the parabola through values[j_best - 1 .. j_best + 1], and peak the parabola's value there.
# d = 0 and peak = values[j_best] when the maximum is at the end of the window, when the parabola does not open downward, or when the vertex leaves the half-sample interval.
@njit(cache=True)
def _helper_best_phase(
    values: np.ndarray,  # values = y_j (input units) - sampled function at each phase - type float array of length n_phase
) -> tuple[
    int,  # return[0] = j_best (1) - phase index of the discrete maximum - type int scalar
    float,  # return[1] = d (samples) - vertex offset from j_best in (-1/2, 1/2) - type float scalar
    float,  # return[2] = peak (input units) - parabola value at the vertex - type float scalar
]:
    n_phase = values.shape[0]
    j_best = 0
    # the first sample of the largest value is the discrete maximum.
    for j in range(1, n_phase):
        # a strictly larger value moves the maximum.
        if values[j] > values[j_best]:
            j_best = j
    v0 = values[j_best]
    d = 0.0
    peak = v0
    # the parabola needs a sample on each side of the maximum.
    if 0 < j_best < n_phase - 1:
        # read the neighbours on either side of the maximum.
        v_minus = values[j_best - 1]
        v_plus = values[j_best + 1]
        curvature = v_minus - 2.0 * v0 + v_plus              # second difference - < 0 when the parabola opens downward
        # only a downward parabola has a maximum at its vertex.
        if curvature < 0.0:
            # vertex of the parabola through three equally spaced samples.
            vertex_offset = 0.5 * (v_minus - v_plus) / curvature
            # keep the vertex only inside the half-sample interval of j_best.
            if -0.5 < vertex_offset < 0.5:
                d = vertex_offset
                peak = v0 - 0.125 * (v_minus - v_plus) * (v_minus - v_plus) / curvature  # parabola value at the vertex
    return (
        j_best,
        d,
        peak,
    )


# y at the fractional phase j_best + d, by the quadratic through y[j_best - 1 .. j_best + 1] (|d| < 1/2).
# so the difference of two such interpolants at the vertex of `_helper_best_phase` equals the vertex value.
@njit(cache=True)
def _helper_at_phase(
    y: np.ndarray,  # y = y_j (input units) - sampled function at each phase - type float array of length n_phase
    j_best: int,  # j_best = j_best (1) - phase index of the discrete maximum - type int scalar
    d: float,  # d = d (samples) - vertex offset from j_best with |d| < 1/2 - type float scalar
) -> float:  # return = y(j_best + d) (input units) - quadratic interpolant at the fractional phase - type float scalar
    # zero offset is the unrefined sample, which may lie at either end of the window.
    if d == 0.0:
        return y[j_best]
    # the quadratic passes through j_best and its two neighbours.
    y_minus = y[j_best - 1]
    y0 = y[j_best]
    y_plus = y[j_best + 1]
    # evaluate the quadratic through the three samples at offset d.
    return y0 + 0.5 * d * (y_plus - y_minus) + 0.5 * d * d * (y_plus - 2.0 * y0 + y_minus)


# small-signal EO
# small-signal EO response at the reverse bias v_bias (V) and the frequencies f_hz (Hz) (module comments).
# in W per V of driver source voltage, or per V of junction voltage when drv is None.
def physics_eo_response(
    ring: RingTCMT,  # ring = ring (mixed units) - constant coupling rates and junction-voltage tables of one ring - type RingTCMT
    drv: DriverJunction | None,  # drv = driver (mixed units) - driver and junction network, or None for a response per volt of junction voltage - type DriverJunction or None
    v_bias: float,  # v_bias = V_bias (V) - reverse junction bias - type float scalar
    f_hz: ArrayLike,  # f_hz = f (Hz) - modulation frequencies - type ArrayLike of length n_f
    *,
    port: str = "through",  # port = port (1) - "through", "drop" or "refl" - type str scalar
    p_in_w: float = 1e-3,  # p_in_w = P_in (W) - optical power at the ring input port - type float scalar
    include_driver: bool = False,  # include_driver = flag (1) - include the Gaussian driver edge in the electrical response - type bool scalar
    loss_modulation: bool = True,  # loss_modulation = flag (1) - include dkappa_i/dV in the optical response - type bool scalar
) -> np.ndarray:  # return = H (W/V) - complex small-signal port power response at each frequency - type complex array of length n_f
    response = ring.physics_optical_response(v_bias, f_hz, port=port, p_in_w=p_in_w, loss_modulation=loss_modulation)
    # the electrical V_j/V_src refers the optical response to the driver source voltage.
    if drv is not None:
        response = response * drv.physics_electrical_response(v_bias, f_hz, include_driver=include_driver)  # optical W/V_j times electrical V_j/V_src
    return response


# (f_3dB (Hz), peaking (dB)) from a sampled response h(f) on an increasing grid that starts near DC.
# f_3dB is the first crossing of |h/h[0]|^2 = 1/2 (linear interpolation in |h|^2).
# the peaking is the largest
# 20 log10 |h/h[0]| before it.
# returns (nan, nan) when h[0] = 0, and inf for f_3dB if the response never drops below 1/2.
def physics_bandwidth_3db(
    f_hz: ArrayLike,  # f_hz = f (Hz) - increasing frequencies starting near DC - type ArrayLike of length n_f
    h: ArrayLike,  # h = h(f) (response units) - sampled response at each frequency - type ArrayLike of length n_f
) -> tuple[
    float,  # return[0] = f_3dB (Hz) - first half-power crossing, inf if none, nan for zero DC response - type float scalar
    float,  # return[1] = peaking (dB) - largest gain before the crossing - type float scalar
]:
    frequencies = np.asarray(f_hz, dtype=float)
    # |h|^2 is the power gain at each frequency.
    power = np.abs(np.asarray(h)) ** 2
    # a zero DC response leaves no reference for the half-power level.
    if power[0] == 0:
        return (
            float("nan"),
            float("nan"),
        )
    # power gain relative to the DC sample.
    relative_power = power / power[0]
    below = np.nonzero(relative_power < 0.5)[0]
    # a response that never falls to half power has no crossing on this grid.
    if below.size == 0:
        # peaking is 10 log10 of the largest relative power gain.
        return (
            float("inf"),
            float(10 * np.log10(relative_power.max())),
        )
    # i is the first sample below half power.
    i = int(below[0])
    # linear interpolation in |h|^2 between the samples that bracket half power.
    crossing_hz = frequencies[i - 1] + (0.5 - relative_power[i - 1]) * (frequencies[i] - frequencies[i - 1]) / (relative_power[i] - relative_power[i - 1])
    # peaking is the largest gain before the crossing, floored at 0 dB.
    return (
        float(crossing_hz),
        float(10 * np.log10(max(relative_power[:i].max(), 1.0))),
    )


# 3 dB bandwidth and peaking of the small-signal EO response at v_bias (V) (module comments), refined by brentq.
# returns {"f3db_hz", "peaking_db", "f_hz", "h_rel" (complex h/h(f->0)), "x_bias", "fwhm_hz", "rc_pole_hz"}.
# f3db_hz and peaking_db are nan (and h_rel nan) when the DC response vanishes (x = 0 without loss modulation).
def physics_eo_bandwidth(
    ring: RingTCMT,  # ring = ring (mixed units) - constant coupling rates and junction-voltage tables of one ring - type RingTCMT
    drv: DriverJunction | None,  # drv = driver (mixed units) - driver and junction network, or None for a response per volt of junction voltage - type DriverJunction or None
    v_bias: float,  # v_bias = V_bias (V) - reverse junction bias - type float scalar
    *,
    port: str = "through",  # port = port (1) - "through", "drop" or "refl" - type str scalar
    include_driver: bool = False,  # include_driver = flag (1) - include the Gaussian driver edge in the electrical response - type bool scalar
    loss_modulation: bool = True,  # loss_modulation = flag (1) - include dkappa_i/dV in the optical response - type bool scalar
    f_max_hz: float | None = None,  # f_max_hz = f_max (Hz) - highest scanned frequency, or None for eight optical linewidths - type float scalar or None
    n: int = 4001,  # n = n (1) - number of scanned frequencies - type int scalar
) -> dict:  # return = bandwidth (mixed units) - f3db_hz, peaking_db, f_hz, h_rel, x_bias, fwhm_hz and rc_pole_hz - type dict
    from scipy.optimize import brentq

    linewidth_hz = float(ring.physics_linewidth(v_bias))
    # without a supplied limit the scan reaches eight optical linewidths.
    if f_max_hz is None:
        f_max_hz = 8.0 * linewidth_hz  # eight linewidths kappa/(2 pi)
    # the grid starts a thousandth of one spacing above DC.
    frequencies = np.linspace(f_max_hz / n * 1e-3, f_max_hz, n)

    # EO response at the frequencies ff with the port, driver and loss settings of this scan.
    scan_eo_response = partial(physics_eo_response, ring, drv, v_bias, port=port, include_driver=include_driver,
                               loss_modulation=loss_modulation)

    # At zero frequency both the optical and electrical transfer functions give their static gain.
    h0 = scan_eo_response(np.array([0.0]))[0]
    # Natural scale of the response (W/V at the 1 mW of physics_eo_response) - P_in |dDelta/dV, dkappa_i/dV| / kappa.
    # a DC gain below 1e-9 of it leaves no 3 dB point to define.
    # That happens with the laser on resonance and no loss modulation - pure index modulation then gives no first-order intensity modulation (section 5.6).
    scale = 1e-3 * (abs(ring.physics_detuning_slope(v_bias)) + (abs(ring.physics_intrinsic_loss_slope(v_bias)) if loss_modulation else 0.0)) \
        / float(ring.physics_total_decay_rate(v_bias))
    # a vanishing DC gain returns nan bandwidth, peaking and relative response.
    if not abs(h0) > 1e-9 * scale:
        nan = float("nan")
        # report the scan grid with undefined bandwidth results.
        return {"f3db_hz": nan, "peaking_db": nan, "f_hz": frequencies, "h_rel": np.full(frequencies.shape,
            complex(nan, nan)),
                "x_bias": float(ring.physics_normalized_detuning(v_bias)), "fwhm_hz": linewidth_hz,
                "rc_pole_hz": drv.physics_rc_pole_frequency(v_bias) if drv is not None else float("inf")}  # no driver gives an infinite RC pole
    # normalize the response to its DC value.
    h_rel = scan_eo_response(frequencies) / h0
    # grid estimate of f_3dB and peaking, with the unit DC reference prepended.
    bandwidth_hz, peak_db = physics_bandwidth_3db(np.concatenate([[0.0], frequencies]), np.concatenate([[1.0 + 0j], h_rel]))
    # refine a finite grid crossing with brentq on the exact response.
    if np.isfinite(bandwidth_hz):
        # half_power_gap is zero where |h/h0|^2 = 1/2.
        half_power_gap = partial(_physics_relative_half_power_gap, eo_response=scan_eo_response, h0=h0)
        # i is the first grid index at or above the grid crossing.
        i = int(np.searchsorted(frequencies, bandwidth_hz))
        # the bracket starts at the grid sample below the crossing, or at the DC point.
        lo = frequencies[max(i - 1, 0)] if i > 0 else 0.0
        hi = frequencies[min(i, n - 1)]
        # refine only when the bracket straddles half power.
        if half_power_gap(lo) > 0 > half_power_gap(hi):
            bandwidth_hz = float(brentq(half_power_gap, lo, hi, xtol=np.finfo(float).tiny, rtol=1e-12))
    # a missing driver has no RC pole, so it is reported as infinite.
    return {"f3db_hz": bandwidth_hz, "peaking_db": peak_db, "f_hz": frequencies, "h_rel": h_rel,
        "x_bias": float(ring.physics_normalized_detuning(v_bias)),
            "fwhm_hz": linewidth_hz, "rc_pole_hz": drv.physics_rc_pole_frequency(v_bias) if drv is not None else float("inf")}


# |h(x)/h0|^2 - 1/2 of an EO response at the frequency x (Hz).
def _physics_relative_half_power_gap(
    x: float,  # x = f (Hz) - modulation frequency - type float scalar
    *,
    eo_response: Callable[[np.ndarray], np.ndarray],  # eo_response = H (W/V) - EO response at an array of frequencies - type Callable returning a complex array of the input length
    h0: complex,  # h0 = h0 (W/V) - DC reference response - type complex scalar
) -> float:  # return = |h/h0|^2 - 1/2 (1) - relative power gain minus one half - type float scalar
    # the gap is zero where |h/h0|^2 = 1/2.
    return abs(eo_response(np.array([x]))[0] / h0) ** 2 - 0.5
