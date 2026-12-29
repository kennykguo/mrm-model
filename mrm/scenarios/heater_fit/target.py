# Describe the temperature trajectory measured at the victim and the physical quantity it represents.
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import ArrayLike

from .. import profiles
from mrm.params.device_relations.tuning_curve import solver_ring_rise_from_shift

from mrm.units import C0

# Reference wavelength of the LIGHTMATTER_2026 O-band grid, m - 1310 nm (channel_plan centre, c/1310 nm = 228.849 THz - LM26-P).
LAMBDA_REF_M = 1310e-9
# Lightmatter's printed ~15 GHz/degC (an aside in the LM26-P paper, section 1) as a wavelength sensitivity at 1310 nm, m/K - 15e9 * lambda^2 / c = 85.86 pm/K.
# Used only to express a printed degC as a resonance shift.
LM_DLAMBDA_DT_M_PER_K = 15.0e9 * LAMBDA_REF_M ** 2 / C0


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

    # Check the measured profile, its time coverage and its physical interpretation before using it in a heater fit.
    def __post_init__(
        self: AggressorTarget,  # self = target (mixed units) - measured waveform, its temperature reference and its physical interpretation - type AggressorTarget
    ) -> (
        None  # return = None - check and store the physical data used by this record - type None
    ):
        # A plotted temperature can specify a thermometer reading or a resonance displacement labeled in kelvin.
        if self.units not in ("resonance", "temperature"):
            # The conversion into required ring temperature depends on which reference was measured.
            raise ValueError(f"target units must be resonance or temperature, got {self.units!r}")
        # Each supported form supplies an explicit physical waveform rule or a measured time table.
        if self.form not in ("rectified_sine", "trapezoid", "table"):
            # An unknown shape has no measurement trajectory for the optimizer to reproduce.
            raise ValueError(f"unknown target form {self.form!r}")
        # A one-shot trajectory needs the duration of the observation from rest.
        if self.period_s is None:
            # Its fitting horizon must contain a positive finite span of physical time.
            if self.horizon_s is None or not math.isfinite(self.horizon_s) or self.horizon_s <= 0:
                # Otherwise the power grid has no observation interval to fit.
                raise ValueError("a one-shot target needs a positive finite horizon_s")
        # A repeating target needs a finite positive period to determine its phase.
        elif not math.isfinite(self.period_s) or self.period_s <= 0:
            # An unbounded or reversed cycle cannot be repeated on a physical clock.
            raise ValueError("period_s must be finite and > 0")
        # A finite starting level, excursion and phase locate the measured temperature at a given time.
        if not all(map(math.isfinite, (self.t_base_k, self.t_max_k, self.t_low_k, self.delta_k, self.phase_s))):
            # Missing inputs cannot determine a physical target temperature.
            raise ValueError("target temperatures, excursion and phase must be finite")
        # A trapezoid spends separate intervals rising, holding its peak and falling.
        if self.form == "trapezoid":
            edges = (self.rise_s, self.high_s, self.fall_s)
            # Each segment must occupy a finite nonnegative duration.
            if not all(math.isfinite(edge) and edge >= 0 for edge in edges):
                # Invalid durations make the order of the physical transitions ambiguous.
                raise ValueError("trapezoid rise, hold and fall durations must be finite and nonnegative")
            # A periodic trajectory must complete these phases before its next cycle begins.
            if self.period_s is not None and sum(edges) > self.period_s:
                # A one-shot fit can end mid-ramp, while repeated ramps cannot overlap the next cycle.
                raise ValueError("trapezoid edges must fit in the repeat period")
        # A table supplies an ordered temperature reading at each stored time.
        if self.form == "table":
            times_s = np.array(self.table_t_s, dtype=np.float64, copy=True)
            temperatures_k = np.array(self.table_k, dtype=np.float64, copy=True)
            # Interpolation requires a one-dimensional sequence with at least two matched time and temperature samples.
            if times_s.ndim != 1 or times_s.shape != temperatures_k.shape or times_s.size < 2:
                # Missing or unmatched endpoints leave no unique temperature trajectory.
                raise ValueError("table target needs at least two times with corresponding temperatures")
            # Each segment needs a finite temperature change and a positive time between its endpoints.
            if not np.isfinite(times_s).all() or not np.isfinite(temperatures_k).all() or np.any(np.diff(times_s) <= 0):
                # Nonfinite or reversed readings cannot define a physical interpolation slope.
                raise ValueError("target needs finite readings and strictly increasing times")
            # A complete periodic table must fit within one cycle before returning to its first sample.
            if self.period_s is not None and times_s[-1] - times_s[0] > self.period_s:
                # Overlapping two cycles leaves more than one reading assigned to the same phase.
                raise ValueError("the tabulated target exceeds its repeat period")
            times_s.setflags(write=False)
            # Freeze the copied readings so that the saved target and the fitted one remain identical.
            temperatures_k.setflags(write=False)
            object.__setattr__(self, "table_t_s", times_s)
            object.__setattr__(self, "table_k", temperatures_k)
        # A thermometer fraction represents the portion of the ring’s excursion observed at the probe.
        if not 0 < self.thermometer_fraction <= 1.0:
            # A zero or out-of-range fraction cannot convert the probe reading to a ring temperature rise.
            raise ValueError("thermometer_fraction must be in (0, 1]")
        # The published wavelength-per-kelvin scale for a resonance target must be finite and positive.
        if not math.isfinite(self.s_ref_m_per_k) or self.s_ref_m_per_k <= 0:
            # An invalid scale cannot convert the plotted temperature axis to a physical wavelength shift.
            raise ValueError("s_ref_m_per_k must be positive and finite")

    # the printed trajectory and the targets derived from it printed temperature T_p(t) in K.
    def physics_plotted_temperature(
        self: AggressorTarget,  # self = target (mixed units) - measured waveform, its temperature reference and its physical interpretation - type AggressorTarget
        t_s: ArrayLike,  # t_s = time (s) - elapsed times, scalar or array of any shape - type ArrayLike
    ) -> (
        np.ndarray | np.float64  # return = reading (K) - printed measurement temperature at each supplied time with the input shape - type np.ndarray | np.float64
    ):
        # x is local time in seconds after adding the measured phase offset to the sample time.
        x = np.asarray(t_s, dtype=np.float64) + self.phase_s
        # The printed rectified sine starts at its maximum and cools through one half-wave.
        if self.form == "rectified_sine":
            # Use the full repeat period for a cycling disturbance and the observation horizon for a single half-wave.
            duration = self.period_s if self.period_s is not None else self.horizon_s
            # A one-shot does not start a second heating cycle after the observed excursion.
            if self.period_s is None:
                # Clamp elapsed time to its single observation interval so the endpoints remain held outside the pulse.
                x = np.clip(x, 0.0, duration)
            # The plotted temperature is its maximum minus delta_k times the unit rectified sine of the local cycle phase.
            return self.t_max_k - self.delta_k * profiles.helper_rectified_sine_profile(x, duration)
        # A trapezoidal pulse rises from its low temperature through the specified positive or negative excursion.
        if self.form == "trapezoid":
            # Add delta_k times the normalized trapezoid to its low temperature, wrapping only for a repeating target.
            return self.t_low_k + self.delta_k * profiles.helper_trapezoid_profile(
                x, self.period_s, self.rise_s, self.high_s, self.fall_s)
        times_s = np.asarray(self.table_t_s, dtype=np.float64)
        temperatures_k = np.asarray(self.table_k, dtype=np.float64)
        # A repeating measurement interpolates its final temperature back to its first level.
        if self.period_s is not None:
            # Phase relative to the first stored time is (x-t_first) modulo the repeat period.
            x = times_s[0] + np.mod(x - times_s[0], self.period_s)
            # Append the first temperature one period later to include the closing segment in the interpolation.
            return np.interp(x, np.append(times_s, times_s[0] + self.period_s), np.append(temperatures_k,
                temperatures_k[0]))
        # A one-shot measurement interpolates adjacent readings and holds the observed endpoints outside its time range.
        return np.interp(x, times_s, temperatures_k)

    # t_p(t) - t_base_k (K).
    def physics_plotted_excursion(
        self: AggressorTarget,  # self = target (mixed units) - measured waveform, its temperature reference and its physical interpretation - type AggressorTarget
        t_s: ArrayLike,  # t_s = time (s) - elapsed times, scalar or array of any shape - type ArrayLike
    ) -> (
        np.ndarray | np.float64  # return = change (K) - plotted temperature relative to its heater-off baseline with the input time shape - type np.ndarray | np.float64
    ):
        # Subtract the aggressor-off baseline in K so a constant measured temperature represents zero heating change at that baseline.
        return self.physics_plotted_temperature(t_s) - self.t_base_k

    # resonance target s_ref (T_p - T_base), m (`resonance` referencing).
    def physics_target_resonance_shift(
        self: AggressorTarget,  # self = target (mixed units) - measured waveform, its temperature reference and its physical interpretation - type AggressorTarget
        t_s: ArrayLike,  # t_s = time (s) - elapsed times, scalar or array of any shape - type ArrayLike
    ) -> (
        np.ndarray | np.float64  # return = shift (m) - wavelength target implied by the plotted temperature change with the input time shape - type np.ndarray | np.float64
    ):
        # The wavelength target in metres equals the published reference slope in m/K times the plotted excursion in kelvin.
        return self.s_ref_m_per_k * self.physics_plotted_excursion(t_s)

    # return the ring rise in K needed to reproduce the target at the given times.
    # for resonance referencing, invert the model's temperature law once.
    # start at `ring_t0_k`, or the target base when omitted.
    # use lock temperature to model an already locked ring.
    # temperature-dependent sensitivity makes this differ from the heater-off result by about six percent for a 50 K offset at the lightmatter_2026_eight_ring_transmitter beta.
    # first order removes that difference.
    # temperature referencing instead divides the plotted excursion by the thermometer fraction.
    def solver_target_ring_rise(
        self: AggressorTarget,  # self = target (mixed units) - measured waveform, its temperature reference and its physical interpretation - type AggressorTarget
        t_s: ArrayLike,  # t_s = time (s) - elapsed times, scalar or array of any shape - type ArrayLike
        *,
        s0_m_per_k: float | None = None,  # s0_m_per_k = s0 (m/K) - ring wavelength sensitivity, required for a resonance-referenced target - type float | None
        beta_per_k: float = 0.0,  # beta_per_k = beta (1/K) - fractional linear change in wavelength sensitivity per kelvin - type float scalar
        t_ref_k: float | None = None,  # t_ref_k = reference (K) - temperature where the sensitivity equals s0 or None to use the starting temperature - type float | None
        ring_t0_k: float | None = None,  # ring_t0_k = start (K) - optional initial ring temperature including any heat present before the disturbance - type float | None
    ) -> (
        np.ndarray | np.float64  # return = rise (K) - ring temperature rise required by the chosen interpretation with the input time shape - type np.ndarray | np.float64
    ):
        # A thermometer reports a particular fraction of the actual ring-temperature excursion.
        if self.units == "temperature":
            # Dividing the probe excursion by that positive fraction recovers the rise needed at the ring.
            return self.physics_plotted_excursion(t_s) / self.thermometer_fraction
        # A wavelength displacement instead requires the modeled slope of the ring's resonance with temperature.
        if s0_m_per_k is None:
            # Without the tuning slope there is no unique temperature associated with that displacement.
            raise ValueError("a resonance target needs the model's dlambda/dT (s0_m_per_k, beta_per_k, t_ref_k)")
        # Invert the wavelength shift from the ring’s actual initial temperature when known, or use the published baseline.
        return solver_ring_rise_from_shift(self.physics_target_resonance_shift(t_s), s0_m_per_k=s0_m_per_k, beta_per_k=beta_per_k,
                                   t_ref_k=t_ref_k, t_base_k=self.t_base_k if ring_t0_k is None else ring_t0_k)

    # peak |dT_p/dt| of the printed trajectory, K/s (rectified sine — pi delta / P).
    def physics_peak_temperature_rate(
        self: AggressorTarget,  # self = target (mixed units) - measured waveform, its temperature reference and its physical interpretation - type AggressorTarget
    ) -> (
        float  # return = rate (K/s) - largest magnitude of temperature change per second including the return segment or infinity at a jump - type float scalar
    ):
        # The largest magnitude of a temperature derivative depends on the absolute excursion in kelvin.
        amplitude = abs(self.delta_k)
        # A rectified sine has a maximum slope at either end of its half-wave.
        if self.form == "rectified_sine":
            # Its half-wave occupies one periodic cycle or the specified horizon of a single event.
            duration = self.period_s if self.period_s is not None else self.horizon_s
            # Differentiating the unit half-sine gives a peak rate pi times the temperature amplitude divided by its duration.
            return math.pi * amplitude / duration
        # The two moving edges of a trapezoid determine the greatest rate of temperature change.
        if self.form == "trapezoid":
            # Zero excursion or a gate that stays permanently high or low gives a constant temperature over its cycle.
            if amplitude == 0 or self.rise_s + self.fall_s == 0 and (self.high_s == 0 or self.period_s == self.high_s):
                # The derivative of a constant temperature is zero.
                return 0.0
            # A nonzero temperature change with zero rise or fall duration is an instantaneous jump of the idealized signal.
            if self.rise_s == 0 or self.fall_s == 0:
                # No finite K/s rate bounds that jump.
                return math.inf
            # Dividing the excursion by the shorter finite edge duration gives the steeper temperature slope.
            return amplitude / min(self.rise_s, self.fall_s)
        times_s = self.table_t_s
        temperatures_k = self.table_k
        # Each tabulated segment has constant slope equal to its change in temperature divided by its elapsed time.
        peak = float(np.max(np.abs(np.diff(temperatures_k) / np.diff(times_s))))
        # A repeating signal must also move from the final stored temperature back to its first.
        if self.period_s is not None and temperatures_k[0] != temperatures_k[-1]:
            # The duration of that return equals one period minus the time already spanned by the table.
            closing_s = self.period_s - (times_s[-1] - times_s[0])
            # Different readings at two representations of the same phase give a jump at the seam.
            if closing_s == 0:
                # A finite difference in zero time has no finite peak rate.
                return math.inf
            # Compare the magnitude of the closing slope with the largest slope measured between stored samples.
            peak = max(peak, abs(float(temperatures_k[-1] - temperatures_k[0])) / closing_s)
        return peak

    # Sum the magnitude of all temperature changes around the physical cycle and divide by its duration.
    def physics_mean_temperature_rate(
        self: AggressorTarget,  # self = target (mixed units) - measured waveform, its temperature reference and its physical interpretation - type AggressorTarget
    ) -> (
        float  # return = rate (K/s) - total absolute temperature change over one period divided by its duration - type float scalar
    ):
        # A cycle-mean rate needs a repeat period defining the averaging interval.
        if self.period_s is None:
            # A single event has no such cycle length.
            raise ValueError("mean rate needs a periodic target")
        # Absolute differences add the distances traveled by a piecewise-linear temperature trajectory.
        if self.form == "table":
            # Total variation includes all adjacent changes plus the temperature change across the seam.
            variation = np.sum(np.abs(np.diff(self.table_k))) + abs(self.table_k[-1] - self.table_k[0])
            # Total travel in kelvin divided by the period in seconds gives the mean absolute rate including jumps.
            return float(variation / self.period_s)
        # A square waveform with zero on-time or zero off-time never changes its level during the cycle.
        if self.form == "trapezoid" and self.rise_s + self.fall_s == 0 and self.high_s in (0, self.period_s):
            # The cycle mean of the absolute derivative of that constant is zero.
            return 0.0
        # A nonconstant analytic cycle traverses the full excursion twice, once on each side of the peak.
        return 2.0 * abs(self.delta_k) / self.period_s

    # jSON-friendly description (in the calibration record and the scenario fingerprint).
    def packing_target_record(
        self: AggressorTarget,  # self = target (mixed units) - measured waveform, its temperature reference and its physical interpretation - type AggressorTarget
    ) -> (
        dict  # return = record (mixed units) - target definition, measurement interpretation and source used for reproduction - type dict
    ):
        description = {k: getattr(self, k) for k in ("units", "form", "period_s", "t_base_k", "t_max_k", "t_low_k",
                                           "delta_k", "rise_s", "high_s", "fall_s", "phase_s", "horizon_s",
                                           "s_ref_m_per_k", "thermometer_fraction", "name", "provenance",
                                           "source", "note")}
        # Only a measured table requires storing its time and temperature samples to reproduce the target.
        if self.form == "table":
            description["table_t_s"] = np.asarray(self.table_t_s, dtype=np.float64).tolist()
            description["table_k"] = np.asarray(self.table_k, dtype=np.float64).tolist()
        return description
