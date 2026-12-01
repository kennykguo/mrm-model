# Represent the heat path from a source to one ring as a sum of decaying modes.
from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import ArrayLike

from mrm.plant.heat.system import ThermalSystem
from mrm.plant.heat.ramps import physics_integrated_unit_step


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

    # Validate the exponential modes and keep a private copy of the physical path used for this fit.
    def __post_init__(
        self: FosterResponse,  # self = path (K/W) - pole time constants, gains and provenance for one heater and one ring - type FosterResponse
    ) -> (
        None  # return = None - check and store the physical data used by this record - type None
    ):
        time_constants_s = np.atleast_1d(np.array(self.taus_s, dtype=np.float64, copy=True))
        residues_k_per_w = np.atleast_1d(np.array(self.res_k_per_w, dtype=np.float64, copy=True))
        # Each thermal mode needs one pole time constant and one steady gain.
        if time_constants_s.shape != residues_k_per_w.shape or time_constants_s.ndim != 1 or not time_constants_s.size:
            # Empty or mismatched vectors cannot pair thermal memory with the heat it carries.
            raise ValueError("taus_s and res_k_per_w must be nonempty 1-D arrays of the same length")
        # Each modeled decay must have a finite positive time constant and a finite steady gain.
        if not np.isfinite(time_constants_s).all() or np.any(time_constants_s <= 0) or not np.isfinite(residues_k_per_w).all():
            # An infinite pole would contribute no heat at finite times yet claim a nonzero steady response.
            raise ValueError("time constants must be finite and > 0, and residues finite")
        time_constants_s.setflags(write=False)
        residues_k_per_w.setflags(write=False)
        # Read-only copies prevent subsequent caller edits from changing the calibrated transfer path.
        object.__setattr__(self, "taus_s", time_constants_s)
        object.__setattr__(self, "res_k_per_w", residues_k_per_w)

    # g(t) in K/W (0 for t <= 0).
    def physics_step_response(
        self: FosterResponse,  # self = path (K/W) - pole time constants, gains and provenance for one heater and one ring - type FosterResponse
        t_s: ArrayLike,  # t_s = time (s) - elapsed times, scalar or array of any shape - type ArrayLike
    ) -> (
        np.ndarray  # return = step (K/W) - rise per applied watt at each query time with the shape of the time input - type np.ndarray
    ):
        time_s = np.asarray(t_s, dtype=np.float64)[..., None]
        # A step of one watt develops r*(1-exp(-t/tau)) K per thermal pole after onset. Sum over the pole axis.
        rise_per_w = np.sum(self.res_k_per_w * -np.expm1(-np.clip(time_s, 0, None) / self.taus_s), axis=-1)
        return np.where(time_s[..., 0] > 0, rise_per_w, 0.0)

    # return the integral of the step response in K s/W, zero before time zero.
    # use a series for small time relative to each time constant to avoid loss of precision when nearly equal terms would otherwise be subtracted.
    def physics_integrated_step(
        self: FosterResponse,  # self = path (K/W) - pole time constants, gains and provenance for one heater and one ring - type FosterResponse
        t_s: ArrayLike,  # t_s = time (s) - elapsed times, scalar or array of any shape - type ArrayLike
    ) -> (
        np.ndarray | np.float64  # return = integral (K s/W) - area under the step response at each query time with the shape of the time input - type np.ndarray | np.float64
    ):
        time_s = np.asarray(t_s, dtype=float)[..., None]
        integrals = physics_integrated_unit_step(time_s, self.taus_s)
        # Multiply each pole's integrated unit step in seconds by its steady gain in K/W and sum over poles.
        return np.sum(self.res_k_per_w * integrals, axis=-1)

    # steady-state rise per watt, K/W (g at t = infinity).
    def physics_steady_gain(
        self: FosterResponse,  # self = path (K/W) - pole time constants, gains and provenance for one heater and one ring - type FosterResponse
    ) -> (
        float  # return = gain (K/W) - final temperature rise per watt after every pole has settled - type float scalar
    ):
        # At long times every unit step reaches its own settled gain, so their sum is the total gain in K/W.
        return float(np.sum(self.res_k_per_w))

    # jSON-friendly description, stored in the calibration record.
    def packing_response_record(
        self: FosterResponse,  # self = path (K/W) - pole time constants, gains and provenance for one heater and one ring - type FosterResponse
    ) -> (
        dict  # return = record (mixed units) - actual thermal poles, steady gains and source metadata saved with the heater fit - type dict
    ):
        return {**dict(self.info), "form": "foster", "taus_s": self.taus_s.tolist(), "res_k_per_w": self.res_k_per_w.tolist()}


# a FosterResponse (made from any object with taus_s / res_k_per_w), or the callable step response itself.
def helper_thermal_response(
    r: object,  # r = response (K/W) - exponential thermal path, equivalent pole record or callable step response - type object
) -> (
    FosterResponse | Callable  # return = path (K/W) - exponential pole representation or callable for calculating sampled responses - type FosterResponse | Callable
):
    # A stored Foster path already has validated time constants and steady gains.
    if isinstance(r, FosterResponse):
        # Preserve that path's identity and source record when several worlds share it.
        return r
    # Solver-produced pole records may expose the two numerical arrays without using this class.
    if hasattr(r, "taus_s") and hasattr(r, "res_k_per_w"):
        # Construct a validated Foster path from the matching decay times and steady gains.
        return FosterResponse(r.taus_s, r.res_k_per_w)
    # A measured step response may instead be supplied as a function of observation time.
    if callable(r):
        # Returning that function allows direct quadrature of the observed temperature per watt.
        return r
    raise TypeError("a response must be a FosterResponse, an object with taus_s/res_k_per_w, or a callable step "
                    "response g(t) in K/W")


# extract the aggressor-to-victim thermal path for each world.
# select poles by source and observer indices, without importing their class.
# drop residues at or below the requested absolute threshold in K/W.
# return one `FosterResponse` per world.
def assembly_heater_responses(
    system: ThermalSystem,  # system = thermal_system (mixed units) - assembled heat sources, ring observers and pole arrays for all worlds - type ThermalSystem
    *,
    victim_ring: int,  # victim_ring = ring (1) - index of the ring whose temperature the measurement represents - type int scalar
    site: str,  # site = site (1) - name of the local heater in the assembled model - type str scalar
    observer: str = 'ring_mode_weighted',  # observer = observer (1) - name of the temperature observation at the selected ring - type str scalar
    min_abs_res_k_per_w: float = 0.0,  # min_abs_res_k_per_w = threshold (K/W) - discard modes with absolute steady gain no larger than this value - type float scalar
) -> (
    list[FosterResponse]  # return = paths (K/W) - pole temperatures per watt for this heater and ring in each world - type list[FosterResponse]
):
    # Selecting modes by magnitude requires a finite nonnegative cutoff in K/W.
    if not np.isfinite(min_abs_res_k_per_w) or min_abs_res_k_per_w < 0:
        # An invalid threshold cannot identify the heating modes to keep.
        raise ValueError("minimum absolute thermal residue must be finite and nonnegative")
    observer_index = system.helper_observer_index(observer, ring=victim_ring)
    source_index = system.helper_source_index("aggressor", name=site)
    # Both the source and the observer must match so that a neighboring heater's response does not enter the fit.
    path_indices = np.flatnonzero((np.asarray(system.lag_obs) == observer_index) & (np.asarray(system.lag_src) == source_index))
    # An empty selection means the assembled thermal model has no listed path for this source and observer.
    if path_indices.size == 0:
        # There is then no physical relationship from this heater to its requested ring available to fit.
        raise ValueError(f"no thermal path from aggressor {site!r} to {observer} of ring {victim_ring}")
    taus = np.asarray(system.taus_s)[:, path_indices]
    # Extract the same physical modes across all device rows before applying their individual gain threshold.
    residues = np.asarray(system.res_k_per_w)[:, path_indices]
    out = []
    # Process each world's path separately because pole strengths and time constants can vary by device.
    for b in range(taus.shape[0]):
        # Compare magnitudes so that a mode with a meaningful negative residue can still contribute to a cross response.
        keep = np.abs(residues[b]) > min_abs_res_k_per_w
        # A nonempty path before filtering can lose every contributing pole at this world's cutoff.
        if not np.any(keep):
            # Report that the source has no usable response for this device instead of fitting a fictitious heater.
            raise ValueError(f"world {b} has no retained heat path from {site!r} to {observer} of ring {victim_ring}")
        out.append(FosterResponse(taus[b, keep], residues[b, keep],
                                  info={"source": f"thermal system: aggressor {site} -> {observer}[{victim_ring}]",
                                        "world": b}))
    return out


# check knot-power response independently using exact first-order hold per pole.
# `u_w` contains power samples in W separated by h_s seconds.
# interpolate power linearly between samples.
# start pole states at x0, or zero.
# return the summed temperature rise at each sample and the final pole states.
def physics_foster_power_trace(
    resp: FosterResponse,  # resp = response (K/W) - thermal step response of the selected source and observer - type FosterResponse
    u_w: np.ndarray,  # u_w = power (W) - heater levels of shape (samples,) where samples counts equally spaced observation times - type np.ndarray
    h_s: float,  # h_s = interval (s) - elapsed time between adjacent heater power samples - type float scalar
    x0: ArrayLike | None = None,  # x0 = initial_rise (K) - optional initial pole contributions of shape (poles,) where poles counts thermal modes - type ArrayLike | None
) -> tuple[
    np.ndarray,  # return[0] = rise (K) - temperatures of shape (samples,) where samples counts the ordered power readings - type np.ndarray
    np.ndarray,  # return[1] = states (K) - final stored contributions of shape (poles,) where poles counts thermal modes - type np.ndarray
]:

    # tau is the time constant in seconds of each independent thermal pole.
    tau = resp.taus_s
    # r is the settled temperature rise in K/W per pole for power at this heater.
    r = resp.res_k_per_w
    # Integrating a sequence of power knots requires a positive physical sample spacing.
    if not np.isfinite(h_s) or h_s <= 0:
        # A zero, negative or nonfinite interval cannot locate the next response sample.
        raise ValueError("the power samples need a positive finite time interval in seconds")
    power_w = np.asarray(u_w, dtype=np.float64)
    # One time series of finite heater powers drives this source.
    if power_w.ndim != 1 or not power_w.size or not np.isfinite(power_w).all():
        # Empty, nonfinite or multidimensional values cannot define that single input history.
        raise ValueError("heater power must be a nonempty finite one-dimensional trace")
    # x is the initial rise in K per pole. A missing history describes a device initially at rest.
    x = np.zeros_like(tau) if x0 is None else np.array(x0, dtype=np.float64)
    # Each initial contribution must identify a finite temperature in one of this path's modes.
    if x.shape != tau.shape or not np.isfinite(x).all():
        # A different shape cannot provide a distinct starting state for every pole.
        raise ValueError("initial temperature rise needs one finite value per pole")
    # y is the dimensionless elapsed time h/tau in units of each pole's time constant.
    y = h_s / tau
    # a is the retained fraction exp(-y) of the prior pole temperature during this interval.
    a = np.exp(-y)
    # The integral of exponential retention across a normalized interval is (1-exp(-y))/y.
    average_decay = -np.expm1(-y) / y
    # The ending-power weight b1 = 1-average_decay integrates the linearly increasing basis.
    b1 = 1.0 - average_decay
    # The starting-power weight b0 = average_decay-a integrates the linearly decreasing basis.
    b0 = average_decay - a
    # At very short times those two differences subtract nearly equal numbers and can lose the heating response.
    early = y < 1e-3
    if np.any(early):
        # Integrate the two linear power shapes against the exact exponential directly when the closed form cancels.
        nodes, weights = np.polynomial.legendre.leggauss(3)
        # Transform each quadrature node from [-1,1] to its fractional age within this time step.
        fraction = 0.5 * (nodes + 1.0)
        # The unit-gain heat kernel contributes y*exp(-y*s) at fractional age s. Halving the weights maps the integration interval to [0,1].
        kernel = 0.5 * weights * y[early, None] * np.exp(-y[early, None] * fraction)
        # At fractional age s the ending power has weight 1-s in the linear hold. Sum its heat contributions over the nodes.
        b1[early] = kernel @ (1.0 - fraction)
        # The starting power has complementary weight s, integrated over those same positive nodes.
        b0[early] = kernel @ fraction
    rise_k = np.zeros(power_w.size)
    # The starting observer temperature rise equals the sum of its initial pole contributions.
    rise_k[0] = x.sum()
    # Each pair of neighboring power samples defines one linear power segment whose thermal response can be integrated.
    for k in range(power_w.size - 1):
        # The next rise in K is the retained prior rise plus r*(b0*P_start+b1*P_end) for each pole.
        x = a * x + r * (b0 * power_w[k] + b1 * power_w[k + 1])
        # The observer measures the sum of those modal temperature contributions at the end of the interval.
        rise_k[k + 1] = x.sum()
    return (
        rise_k,
        x,
    )
