# Read the fitted heater power and inspect its remaining temperature and wavelength errors.
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import ArrayLike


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
    def helper_knot_count(
        self: CalibratedWaveform,  # self = fit (mixed units) - sampled powers, residuals and provenance across the simulated devices - type CalibratedWaveform
    ) -> (
        int  # return = count (1) - number of heater power values fitted for each device - type int scalar
    ):
        # The time grid stores one timestamp for every fitted heater command.
        return int(self.t_knots_s.size)

    # largest knot power of each world, W (B,).
    @property
    def physics_peak_power_w(
        self: CalibratedWaveform,  # self = fit (mixed units) - sampled powers, residuals and provenance across the simulated devices - type CalibratedWaveform
    ) -> (
        np.ndarray  # return = maximum (W) - shape (worlds,) where worlds counts devices, each reporting its largest heater power - type np.ndarray
    ):
        # The peak of a piecewise-linear power waveform occurs at a knot. Take the maximum along each device's time axis.
        return np.max(self.power_w, axis=1)

    # time-mean power of each world, W (B,) — over one period, or over [0, horizon] for a one-shot waveform.
    # Periodic — the knots are uniform and wrap around, so the time mean is the knot mean.
    # one-shot — the power
    # starts from 0 W at t = 0 (knots at D, ..., n D), so the trapezoid rule gives
    # (p_1 + ... + p_(n-1) + p_n / 2) / n.
    @property
    def physics_mean_power_w(
        self: CalibratedWaveform,  # self = fit (mixed units) - sampled powers, residuals and provenance across the simulated devices - type CalibratedWaveform
    ) -> (
        np.ndarray  # return = average (W) - shape (worlds,) where worlds counts devices, averaged over the whole fitted time interval - type np.ndarray
    ):
        # Boundary knots in a repeating waveform receive equal integration weights over one cycle.
        if self.period_s is not None:
            # The area of each linear segment is its duration times the mean of its endpoints, so the temporal mean equals the knot mean.
            return np.mean(self.power_w, axis=1)
        # n is the number of equal intervals from the zero-power start through the final fitted knot.
        n = self.power_w.shape[1]
        # Interior one-shot knots carry full weight, the final knot half weight, and the first endpoint contributes zero watts.
        return (np.sum(self.power_w[:, :-1], axis=1) + 0.5 * self.power_w[:, -1]) / n

    # power (W) of world b at times t_s (s) — linear between knots.
    # periodic, or held after the last knot.
    # a one-shot waveform starts from 0 W at t = 0.
    def physics_knot_power_at_time(
        self: CalibratedWaveform,  # self = fit (mixed units) - sampled powers, residuals and provenance across the simulated devices - type CalibratedWaveform
        t_s: ArrayLike,  # t_s = time (s) - elapsed times, scalar or array of any shape - type ArrayLike
        b: int = 0,  # b = world (1) - zero-based device row from which to read heater power - type int scalar
    ) -> (
        np.ndarray | np.float64  # return = power (W) - linearly interpolated heater power for the requested device with the supplied time shape - type np.ndarray | np.float64
    ):
        times_s = np.asarray(t_s, dtype=np.float64)
        knot_times_s = self.t_knots_s
        # The selected row must identify a simulated device that contributed to this fit.
        if not 0 <= b < self.power_w.shape[0]:
            # A negative index would silently select another world's heater power.
            raise ValueError(f"world {b} is outside this heater fit")
        power_w = self.power_w[b]
        # A periodic fit joins the last knot to the first power at the end of the cycle.
        if self.period_s is not None:
            # Reduce each query to its cycle phase and interpolate watts through the added closing knot.
            return np.interp(np.mod(times_s, self.period_s), np.append(knot_times_s, self.period_s),
                np.append(power_w, power_w[0]))
        # A one-shot fit starts at zero watts. Add that known endpoint to the fitted knot powers before interpolation.
        return np.interp(times_s, np.concatenate([[0.0], knot_times_s]), np.concatenate([[0.0], power_w]))

    # return the serializable fit record used by the scenario.
    # provenance, source, and note text enter its fingerprint and saved convergence certificates.
    # retain that text when changing comments or local names.
    def packing_fit_record(
        self: CalibratedWaveform,  # self = fit (mixed units) - sampled powers, residuals and provenance across the simulated devices - type CalibratedWaveform
    ) -> (
        dict  # return = record (mixed units) - achieved errors, heater loads, response assumptions and reference temperatures for this fit - type dict
    ):
        # retain this note because it is included in the scenario fingerprint.
        return {
            "provenance": self.provenance, "source": "mrm.scenarios.calibrate.solver_aggressor_power",
            "note": f"calibrated to the {self.units} target (07 P1-4); residual rms "
                    f"{np.array2string(self.residual_rms_k, precision=3)} K",
            "residual_rms_k": self.residual_rms_k.tolist(), "residual_max_k": self.residual_max_k.tolist(),
            "residual_rms_m": None if self.residual_rms_m is None else self.residual_rms_m.tolist(),
            "residual_max_m": None if self.residual_max_m is None else self.residual_max_m.tolist(),
            "offset_k": None if self.offset_k is None else self.offset_k.tolist(),
            "lower_bound_fraction": self.lower_bound_fraction.tolist(),
            "peak_power_w": self.physics_peak_power_w.tolist(), "mean_power_w": self.physics_mean_power_w.tolist(),
            "reg": self.reg, "reg_order": self.reg_order, "n_knots": self.helper_knot_count, "oversample": self.oversample,
            "assumed_thermal_response": list(self.response_info), "target": dict(self.target_info),
            "model": dict(self.model_info),
        }
