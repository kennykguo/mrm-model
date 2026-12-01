# resolve the optical field of one ring during a short data waveform.
# the control plant assumes the field settles within each microsecond tick.
# waveform mode instead uses picosecond steps to resolve photon lifetime and junction edges.
# it supports eye diagrams, EO bandwidth, and LUT generation.
# it is not run at each control tick.
# `RingTCMT.from_plant_params` builds the same ring as the static plant.
# `run` integrates a supplied junction-voltage waveform.
# `optical_response` computes the small-signal response per volt at the junction.
# a1 and a2 are clockwise and counterclockwise field amplitudes in sqrt(J).
# input amplitude s_in is in sqrt(W).
# with exp(+j w t), Delta = w_L - w_r
# in rad/s is positive when the laser is blue of the resonance.
# energy decay rates kappa_i, kappa_e, and kappa_d use 1/s.
# kappa is their sum.
# da1/dt = -(j Delta + kappa/2) a1 - j g a2 - j sqrt(kappa_e) s_in.
# da2/dt = -(j Delta + kappa/2) a2 - j conj(g) a1.
# g is the constant complex backscatter rate in rad/s.
# port amplitudes are s_in - j sqrt(kappa_e) a1 for through, -j sqrt(kappa_d) a1 for drop, -j sqrt(kappa_e) a2 for reflection, and -j sqrt(kappa_d) a2 for the add port.
# squared magnitudes are powers.
# intrinsic loss is kappa_i (|a1|^2 + |a2|^2).
# eta times that loss becomes heat.
# only the resonance order nearest the selected line is represented.
# tables map instantaneous junction voltage to Delta, intrinsic loss, and heat fraction.
# the plant phase model builds these tables, including thermal and junction effects.
# the driver supplies finite voltage edges separately.
# constant backscatter lets the two fields split into independent scalar modes.
# `_mode_step` uses a Simpson estimate of the integrated rate and a forcing correction.
# the step is exact to rounding for constant rates.
# time-varying rates give observed fourth-order convergence in the reference checks.
# half-step voltage samples provide start, midpoint, and end rates.
# small-signal power response combines positive and negative sidebands of the linearized field equation.
# `h_opt_closed_form` checks pure resonance modulation without backscatter.
# see docs/research/03_mrm_compact_models.md for derivations.
# public waveform quantities use SI.
# compiled kernels also run with JIT disabled.
from __future__ import annotations

import cmath
import math
import warnings
from dataclasses import dataclass, field

import numpy as np
from numba import njit

from mrm.units import C0

__all__ = [
    "tcmt_steady_nb", "tcmt_run_nb", "tables_at_nb", "tcmt_run_tables_nb",
    "RingTCMT", "TcmtTrace", "port_powers", "optical_response_rates", "h_opt_closed_form",
]

_TWO_PI = 2.0 * math.pi


# kernels
# solve steady clockwise and counter-clockwise mode amplitudes.
# input - delta = Delta = omega_L-omega_r (rad/s) - laser detuning
# input - kappa_i = kappa_i (1/s) - intrinsic energy decay
# input - kappa_e = kappa_e (1/s) - energy leakage to the bus
# input - kappa_d = kappa_d (1/s) - energy leakage to the drop guide
# input - g = g (rad/s) - complex CW/CCW coupling rate
# input - s_in = s_in (sqrt(W)) - incoming optical field
# output - cw_mode_amplitude = a_cw (sqrt(J)) - clockwise mode amplitude
# output - ccw_mode_amplitude = a_ccw (sqrt(J)) - counter-clockwise mode amplitude
# D = (kappa_i+kappa_e+kappa_d)/2 + i*Delta (1/s).
# a_cw = -i*sqrt(kappa_e)*D*s_in/(D^2+|g|^2).
# a_ccw = -sqrt(kappa_e)*conj(g)*s_in/(D^2+|g|^2).
@njit(cache=True)
def tcmt_steady_nb(delta, kappa_i, kappa_e, kappa_d, g, s_in):
    complex_mode_decay_rate_per_s = 0.5 * (kappa_i + kappa_e + kappa_d) + 1j * delta
    backscatter_rate_magnitude_squared = g.real * g.real + g.imag * g.imag
    coupled_mode_determinant = (
        complex_mode_decay_rate_per_s * complex_mode_decay_rate_per_s + backscatter_rate_magnitude_squared
    )
    through_mode_drive_coefficient = math.sqrt(kappa_e)
    cw_mode_amplitude = (
        -1j * through_mode_drive_coefficient * complex_mode_decay_rate_per_s * s_in / coupled_mode_determinant
    )
    ccw_mode_amplitude = -through_mode_drive_coefficient * g.conjugate() * s_in / coupled_mode_determinant
    return cw_mode_amplitude, ccw_mode_amplitude


# advance du/dt = lambda(t) u + beta with an exponential step.
# lambda_0, lambda_mid, and lambda_1 are the start, midpoint, and end rates.
# h uses the matching time unit.
# Simpson integration supplies the exponent.
# the forcing correction accounts for changing rates.
# constant rates are exact to rounding.
# the LUT reuses this step with time measured in UI.
# input - mode_amplitude = u (mode amplitude units) - field at the start of the step
# input - mode_drive = beta (mode amplitude units/time unit) - constant drive
# input - start_growth_rate = lambda_0 (1/time unit) - complex field evolution rate at the start
# input - midpoint_growth_rate = lambda_mid (1/time unit) - complex field evolution rate at the midpoint
# input - end_growth_rate = lambda_1 (1/time unit) - complex field evolution rate at the end
# input - step_duration = h (time unit) - seconds or normalized unit intervals
# output - return = u_next (mode amplitude units) - field at the end of the step
@njit(cache=True)
def _mode_step(
    mode_amplitude, mode_drive, start_growth_rate, midpoint_growth_rate, end_growth_rate, step_duration
):
    exponent = (
        step_duration * (start_growth_rate + 4.0 * midpoint_growth_rate + end_growth_rate) / 6.0
    )  # Lambda - Simpson's rule for int lambda dt
    half_step_propagator = cmath.exp(0.5 * exponent)
    full_step_propagator = half_step_propagator * half_step_propagator
    mean_growth_rate = exponent / step_duration
    drive_integral_weight = (
        full_step_propagator - 1.0
    ) / mean_growth_rate + step_duration * step_duration * (
        end_growth_rate - start_growth_rate
    ) * half_step_propagator / 12.0
    return full_step_propagator * mode_amplitude + mode_drive * drive_integral_weight


# integrate the CW/CCW TCMT over K = out_a1.shape[0] - 1 steps of h (s).
# delta_half, kappa_i_half (2K+1,) — Delta (rad/s) and kappa_i (1/s) at the half-step instants t0 + j h/2 (even j — grid points, odd j — midpoints).
# kappa_e, kappa_d (1/s) and g (rad/s, complex) are constant.
# s_in (sqrt(W), complex) is the constant input amplitude.
# a1_0, a2_0 — the state at t0 (use `tcmt_steady_nb` for a start in steady state).
# Writes out_a1, out_a2 (K+1,) complex (J^0.5) at the grid points.
@njit(cache=True)
def tcmt_run_nb(h, s_in, kappa_e, kappa_d, g, delta_half, kappa_i_half, a1_0, a2_0, out_a1, out_a2):
    total_coupling_decay_rate = kappa_e + kappa_d  # coupling part of kappa - constant
    backscatter_rate_magnitude = abs(g)
    if backscatter_rate_magnitude > 0.0:
        backscatter_phase_factor = g / backscatter_rate_magnitude  # e^{i theta}
    else:
        backscatter_phase_factor = 1.0 + 0j
    eigenmode_drive = -1j * math.sqrt(kappa_e) * s_in / math.sqrt(2.0)
    inv_sqrt2 = 1.0 / math.sqrt(2.0)
    symmetric_mode_amplitude = (
        a1_0 + backscatter_phase_factor * a2_0
    ) * inv_sqrt2  # eigenmodes of the backscatter coupling
    antisymmetric_mode_amplitude = (a1_0 - backscatter_phase_factor * a2_0) * inv_sqrt2
    out_a1[0] = a1_0
    out_a2[0] = a2_0
    n_steps = out_a1.shape[0] - 1
    for k in range(n_steps):
        j = 2 * k
        start_growth_rate = -(1j * delta_half[j] + 0.5 * (kappa_i_half[j] + total_coupling_decay_rate))
        midpoint_growth_rate = -(
            1j * delta_half[j + 1] + 0.5 * (kappa_i_half[j + 1] + total_coupling_decay_rate)
        )
        end_growth_rate = -(1j * delta_half[j + 2] + 0.5 * (kappa_i_half[j + 2] + total_coupling_decay_rate))
        imaginary_mode_splitting_rate = 1j * backscatter_rate_magnitude
        symmetric_mode_amplitude = _mode_step(
            symmetric_mode_amplitude,
            eigenmode_drive,
            start_growth_rate - imaginary_mode_splitting_rate,
            midpoint_growth_rate - imaginary_mode_splitting_rate,
            end_growth_rate - imaginary_mode_splitting_rate,
            h,
        )
        antisymmetric_mode_amplitude = _mode_step(
            antisymmetric_mode_amplitude,
            eigenmode_drive,
            start_growth_rate + imaginary_mode_splitting_rate,
            midpoint_growth_rate + imaginary_mode_splitting_rate,
            end_growth_rate + imaginary_mode_splitting_rate,
            h,
        )
        out_a1[k + 1] = (symmetric_mode_amplitude + antisymmetric_mode_amplitude) * inv_sqrt2
        out_a2[k + 1] = (
            (symmetric_mode_amplitude - antisymmetric_mode_amplitude)
            * inv_sqrt2
            * backscatter_phase_factor.conjugate()
        )


# delta(V) (rad/s) and kappa_i(V) (1/s) at the junction voltages v (V, reverse positive).
# Linear interpolation of the tables on the increasing grid.
# the end values are held outside it, as mrm.plant.electrical does.
@njit(cache=True)
def tables_at_nb(v, grid, delta_tab, kappa_i_tab, out_delta, out_kappa_i):
    for j in range(v.shape[0]):
        out_delta[j] = np.interp(v[j], grid, delta_tab)
        out_kappa_i[j] = np.interp(v[j], grid, kappa_i_tab)


# a run driven by the junction voltage — v_half (2K+1,) is V_j (V) at the half-step instants.
# the tables give Delta and kappa_i at the instantaneous V_j.
# the run starts in the steady state of v_half[0].
# work_delta and work_kappa_i (2K+1,) are work arrays.
# they hold Delta and kappa_i on the half-step grid afterwards.
@njit(cache=True)
def tcmt_run_tables_nb(
    h,
    s_in,
    kappa_e,
    kappa_d,
    g,
    v_half,
    grid,
    delta_tab,
    kappa_i_tab,
    out_a1,
    out_a2,
    work_delta,
    work_kappa_i,
):
    tables_at_nb(v_half, grid, delta_tab, kappa_i_tab, work_delta, work_kappa_i)
    initial_cw_mode_amplitude, initial_ccw_mode_amplitude = tcmt_steady_nb(
        work_delta[0], work_kappa_i[0], kappa_e, kappa_d, g, s_in
    )
    tcmt_run_nb(
        h,
        s_in,
        kappa_e,
        kappa_d,
        g,
        work_delta,
        work_kappa_i,
        initial_cw_mode_amplitude,
        initial_ccw_mode_amplitude,
        out_a1,
        out_a2,
    )


# outputs
# convert TCMT stored-mode amplitudes to port powers and energies.
# input - a1 = a_cw (sqrt(J)) - clockwise mode amplitude
# input - a2 = a_ccw (sqrt(J)) - counter-clockwise mode amplitude
# input - s_in = s_in (sqrt(W)) - incoming travelling field
# input - kappa_i = kappa_i (1/s) - intrinsic energy decay
# input - kappa_e = kappa_e (1/s) - leakage to the bus
# input - kappa_d = kappa_d (1/s) - leakage to the drop guide
# input - eta = eta (1) - absorbed fraction of intrinsic loss
# output - return['thru'] = P_through (W)
# output - return['drop'] = P_drop (W) - monitor input
# output - return['refl'] = P_reflected (W) - light returned toward the laser
# output - return['add'] = P_add (W) - counter-clockwise drop output
# output - return['loss'] = P_loss (W) - total intrinsic loss
# output - return['abs'] = P_abs (W) - absorbed heat
# output - return['u_cw'] = U_cw (J) - clockwise stored energy
# output - return['u_ccw'] = U_ccw (J) - counter-clockwise stored energy
# P_loss = kappa_i*(|a_cw|^2+|a_ccw|^2), and P_abs = eta*P_loss.
# kappa_i and eta can be arrays aligned with the mode amplitudes.
def port_powers(a1, a2, s_in, kappa_i, kappa_e, kappa_d, eta=1.0) -> dict:
    a1 = np.asarray(a1)
    a2 = np.asarray(a2)
    cw_energy_j = np.abs(a1) ** 2
    ccw_energy_j = np.abs(a2) ** 2
    intrinsic_loss_power_w = np.asarray(kappa_i) * (cw_energy_j + ccw_energy_j)
    return {
        "thru": np.abs(s_in - 1j * math.sqrt(kappa_e) * a1) ** 2,
        "drop": kappa_d * cw_energy_j,
        "refl": kappa_e * ccw_energy_j,
        "add": kappa_d * ccw_energy_j,
        "loss": intrinsic_loss_power_w,
        "abs": np.asarray(eta) * intrinsic_loss_power_w,
        "u_cw": cw_energy_j,
        "u_ccw": ccw_energy_j,
    }


# small-signal optical response H(i 2 pi f) of a ring at constant rates (module comments).
# input — a real perturbation u(t) with dDelta = ddelta u and dkappa_i = dkappa_i u (per unit of u. for resonance modulation delta w_r, ddelta = -1).
# output — the port power change (W per unit of u), complex, for port in {"through", "drop", "refl"}.
# f_hz — array of frequencies (Hz).
# Rates in 1/s, Delta and g in rad/s, s_in in sqrt(W).
# this is the exact linearization of the two-mode TCMT, including backscatter and loss modulation.
def optical_response_rates(
    kappa_i, kappa_e, kappa_d, delta, f_hz, *, ddelta=1.0, dkappa_i=0.0, g=0j, s_in=1.0, port="through"
):
    frequencies = np.atleast_1d(np.asarray(f_hz, dtype=float))
    mode_growth_rate = -(1j * delta + 0.5 * (kappa_i + kappa_e + kappa_d))
    backscatter_rate = complex(g)
    steady_cw_mode_amplitude, steady_ccw_mode_amplitude = tcmt_steady_nb(
        float(delta), float(kappa_i), float(kappa_e), float(kappa_d), backscatter_rate, complex(s_in)
    )
    cw_perturbation_drive = (
        -(1j * ddelta + 0.5 * dkappa_i) * steady_cw_mode_amplitude
    )  # forcing vector f = -(i Delta' + kappa_i'/2) a0
    ccw_perturbation_drive = -(1j * ddelta + 0.5 * dkappa_i) * steady_ccw_mode_amplitude
    # port power P = P0 + 2 Re(k_port da_mode)
    if port == "through":
        steady_through_field = s_in - 1j * math.sqrt(kappa_e) * steady_cw_mode_amplitude
        power_linearization_coefficient, observed_mode_index = (
            np.conj(steady_through_field) * (-1j * math.sqrt(kappa_e)),
            0,
        )
    elif port == "drop":
        power_linearization_coefficient, observed_mode_index = kappa_d * np.conj(steady_cw_mode_amplitude), 0
    elif port == "refl":
        power_linearization_coefficient, observed_mode_index = kappa_e * np.conj(steady_ccw_mode_amplitude), 1
    else:
        raise ValueError("port must be 'through', 'drop' or 'refl'")
    backscatter_rate_magnitude_squared = abs(backscatter_rate) ** 2

    def mode_response(s):
        # (sI - M)^{-1} f with M = [[lam, -i g], [-i g*, lam]] - det = (s - lam)^2 + |g|^2
        laplace_minus_growth_rate = s - mode_growth_rate
        coupled_mode_determinant = (
            laplace_minus_growth_rate * laplace_minus_growth_rate + backscatter_rate_magnitude_squared
        )
        if observed_mode_index == 0:
            return (
                laplace_minus_growth_rate * cw_perturbation_drive
                - 1j * backscatter_rate * ccw_perturbation_drive
            ) / coupled_mode_determinant
        return (
            -1j * backscatter_rate.conjugate() * cw_perturbation_drive
            + laplace_minus_growth_rate * ccw_perturbation_drive
        ) / coupled_mode_determinant

    s = 1j * _TWO_PI * frequencies
    return power_linearization_coefficient * mode_response(s) + np.conj(
        power_linearization_coefficient * mode_response(-s)
    )


# closed-form optical response of compact-model notes section 5.6, per unit input power and per unit resonance modulation delta w_r (rad/s) —
# H(s) = -(dT/dDelta) (1 + s/(kappa_i + kappa_d)) w_n^2/(s^2 + kappa s + w_n^2), w_n^2 = kappa^2/4 + Delta^2,  dT/dDelta = 2 Delta kappa_e (kappa_i + kappa_d)/w_n^4.
# Pure resonance modulation, no backscatter (Sacher & Poon 2008. Karimelahi & Sheikholeslami 2016).
# s = i 2 pi f (complex array).
def h_opt_closed_form(s, kappa_i, kappa_e, kappa_d, delta):
    s = np.asarray(s, dtype=complex)
    total_decay_rate = kappa_i + kappa_e + kappa_d
    natural_frequency_squared = 0.25 * total_decay_rate * total_decay_rate + delta * delta
    d_through_power_fraction_d_detuning = (
        2.0 * delta * kappa_e * (kappa_i + kappa_d) / (natural_frequency_squared * natural_frequency_squared)
    )
    return (
        -d_through_power_fraction_d_detuning
        * (1.0 + s / (kappa_i + kappa_d))
        * natural_frequency_squared
        / (s * s + total_decay_rate * s + natural_frequency_squared)
    )


# ring model
# result of `RingTCMT.run` — grid times t_s (K+1,) (s), mode amplitudes a1, a2 (J^0.5), the junction voltage v_j (V) and the rates delta (rad/s) and kappa_i (1/s) at the grid points, the port powers (W) of `port_powers` and the input power p_in_w (W).
@dataclass
class TcmtTrace:

    t_s: np.ndarray
    v_j: np.ndarray
    a1: np.ndarray
    a2: np.ndarray
    delta: np.ndarray
    kappa_i: np.ndarray
    powers: dict
    p_in_w: float


# one ring for waveform mode — constant coupling rates and the junction-voltage tables at one laser line.
# kappa_e, kappa_d — energy decay rates into the through and drop buses, taken at the LINE wavelength (1/s).
# g — CW <-> CCW coupling (rad/s, complex. 0 without backscatter).
# v_grid (G,) — reverse junction voltage (V).
# delta_tab (G,) — Delta(V) = w_L - w_r(V) (rad/s).
# kappa_i_tab (G,) — intrinsic loss rate (1/s).
# eta_tab (G,) — heat fraction of the loss (-).
# omega_l — laser angular frequency (rad/s, informational).
# meta — provenance of the tables.
@dataclass
class RingTCMT:

    kappa_e: float
    kappa_d: float
    g: complex
    v_grid: np.ndarray
    delta_tab: np.ndarray
    kappa_i_tab: np.ndarray
    eta_tab: np.ndarray
    omega_l: float = float("nan")
    meta: dict = field(default_factory=dict)

    def __post_init__(self):
        self.v_grid = np.ascontiguousarray(np.asarray(self.v_grid, dtype=float))
        grid = self.v_grid
        if grid.ndim != 1 or grid.size < 2 or np.any(np.diff(grid) <= 0):
            raise ValueError("v_grid must be strictly increasing")
        for name in ("delta_tab", "kappa_i_tab", "eta_tab"):
            arr = np.asarray(getattr(self, name), dtype=float)
            if arr.ndim == 0:
                arr = np.full(grid.shape, float(arr))
            if arr.shape != grid.shape or not np.all(np.isfinite(arr)):
                raise ValueError(f"{name} must be finite with the shape of v_grid")
            setattr(self, name, np.ascontiguousarray(arr))
        if np.any(self.kappa_i_tab < 0) or not (self.kappa_e > 0) or not (self.kappa_d >= 0):
            raise ValueError("need kappa_i >= 0, kappa_e > 0, kappa_d >= 0")
        self.kappa_e = float(self.kappa_e)
        self.kappa_d = float(self.kappa_d)
        self.g = complex(self.g)

    # constructors
    # linear tables — Delta(V) = delta_bias + ddelta_dv (V - v_bias) and kappa_i(V) = kappa_i + dkappa_i_dv (V - v_bias) (floored at 0).
    # for analytic checks.
    # physical rings come from `from_plant_params`.
    @classmethod
    def from_rates(cls, kappa_i, kappa_e, kappa_d, delta_bias, *, v_bias=0.0, ddelta_dv=0.0, dkappa_i_dv=0.0,
                   g=0j, eta=1.0, v_span=(-0.5, 4.0), n_grid=451) -> "RingTCMT":
        voltages = np.linspace(float(v_span[0]), float(v_span[1]), int(n_grid))
        detuning = delta_bias + ddelta_dv * (voltages - v_bias)
        intrinsic_loss = np.maximum(kappa_i + dkappa_i_dv * (voltages - v_bias), 0.0)
        return cls(kappa_e, kappa_d, g, voltages, detuning, intrinsic_loss, np.full(voltages.shape, float(eta)),
            meta={"kind": "linear"})

    # build voltage tables from the plant phase model for one world, ring, and line.
    # choose a line index or a wavelength in m.
    # give either ring temperature in K
    # or x_bias = 2 Delta/kappa at v_bias in V.
    # x_bias solves for the temperature
    # that would hold that detuning.
    # heater temperature defaults to ring temperature.
    # with x_bias, the default order is the cold resonance order.
    # warn if reaching it requires a shift outside -0.5 to 1.5 FSR.
    # with explicit temperature, choose the order nearest the line.
    # `order` overrides either choice.
    # convert phase and round-trip attenuation to TCMT rates logarithmically.
    # coupler rates are held at their bias values.
    # intrinsic loss and heat fraction are tabulated across v_grid.
    # backscatter uses the selected order's amplitude divided by round-trip time, when enabled.
    @classmethod
    def from_plant_params(cls, pp, b: int = 0, ring: int = 0, *, v_bias: float, x_bias: float | None = None,
                          t_ring_k: float | None = None, t_heater_k: float | None = None, line: int | None = None,
                          lambda_line_m: float | None = None, backscatter: bool | None = None,
                          v_grid=None, order: int | None = None) -> "RingTCMT":
        from scipy.optimize import brentq

        from mrm.plant import phase
        from mrm.plant.optics import physics_energy_decay_rates_from_ring

        phase_params = phase.PhaseParams.packing_ring_phase_parameters(pp)
        ring_rows = phase_params.ring[b]                 # (N, N_RP) - the phase-model parameters of world b
        table_row = phase_params.helper_junction_table_row(b)            # row of the junction table for world b
        n_rings = ring_rows.shape[0]
        if lambda_line_m is None:
            line_idx = int(pp.layout.ring_to_line[ring]) if line is None else int(line)
            lambda_line_m = C0 / float(np.asarray(pp.laser.line_freq_hz)[b, line_idx])
        lam_lines = np.array([float(lambda_line_m)])     # one line - (L,) = (1,)
        grid = phase_params.grid if v_grid is None else np.asarray(v_grid, dtype=float)

        # (phi (rad), a, eta, K^2 through, K^2 drop, t_rt (s)) of ring `ring` at ring temperature t_ring (K) and junction voltage v (V).
        # evaluate_ring_optical_inputs computes two NRZ levels.
        # both are set to v, and level 0 is returned.
        def optics_at(t_ring, v):
            out = {k: np.zeros((n_rings, 1))
                   for k in ("phi0", "phi1", "a0", "a1", "eta0", "eta1", "k2t", "k2d", "trt")}
            shift, c_j, r_s = np.zeros((n_rings, 2)), np.zeros((n_rings, 2)), np.zeros((n_rings, 2))
            flags = np.zeros(n_rings, np.int8)
            t_ring_arr = np.full(n_rings, float(t_ring))
            t_heater_arr = np.full(n_rings, float(t_ring if t_heater_k is None else t_heater_k))
            v_arr = np.full(n_rings, float(v))
            phase.physics_evaluate_ring_optical_inputs(ring_rows, lam_lines, t_ring_arr, t_heater_arr, v_arr, v_arr, phase_params.grid,
                                  phase_params.dneff[table_row], phase_params.alpha_fca[table_row],
                                  phase_params.capacitance[table_row], phase_params.r_series[table_row],
                                  out["phi0"], out["phi1"], out["a0"], out["a1"], out["eta0"], out["eta1"],
                                  out["k2t"], out["k2d"], out["trt"], shift, c_j, r_s, flags)
            return (out["phi0"][ring, 0], out["a0"][ring, 0], out["eta0"][ring, 0], out["k2t"][ring, 0],
                    out["k2d"][ring, 0], out["trt"][ring, 0])

        if t_ring_k is not None and x_bias is not None:
            raise ValueError("give either t_ring_k or x_bias, not both")
        if t_ring_k is None:
            if x_bias is None:
                raise ValueError("give t_ring_k or x_bias")
            # the lock order is by default the order of the cold resonance (n_eff L = m lambda_res, relation R3 - the convention of mrm.control.models.resonance_detuning_m) - phi = 2 pi m at the line once the comb is shifted by lambda_line - lambda_res.
            # `order` selects another one - order m_cold - k sits k cold FSRs red of lambda_res.
            # first guess - relation R1 inverted for the shift that brings the chosen order to the line.
            t_ref = ring_rows[ring, phase.RING_PARAMETER_COLUMN_REFERENCE_TEMPERATURE]
            s0, beta, t0 = ring_rows[ring, phase.RING_PARAMETER_COLUMN_THERMAL_TUNING_SLOPE], ring_rows[ring, phase.RING_PARAMETER_COLUMN_RELATIVE_THERMAL_TUNING_CURVATURE], ring_rows[ring, phase.RING_PARAMETER_COLUMN_TUNING_EXPANSION_TEMPERATURE]
            lambda_res = ring_rows[ring, phase.RING_PARAMETER_COLUMN_COLD_RESONANCE_WAVELENGTH]
            m_cold = int(round(ring_rows[ring, phase.RING_PARAMETER_COLUMN_EFFECTIVE_INDEX] * ring_rows[ring, phase.RING_PARAMETER_COLUMN_ROUND_TRIP_LENGTH] / lambda_res))
            m_line = m_cold if order is None else int(order)
            fsr_m = lambda_res * lambda_res / (ring_rows[ring, phase.RING_PARAMETER_COLUMN_GROUP_INDEX] * ring_rows[ring, phase.RING_PARAMETER_COLUMN_ROUND_TRIP_LENGTH])
            shift_m = float(lambda_line_m) - lambda_res - (m_cold - m_line) * fsr_m    # comb shift needed (m)
            if order is None and not -0.5 <= shift_m / fsr_m <= 1.5:
                warnings.warn(f"RingTCMT.from_plant_params: the cold-resonance order {m_cold} of ring {ring} (world "
                              f"{b}) needs a comb shift of {shift_m * 1e9:.2f} nm ({shift_m / fsr_m:.2f} FSR) to "
                              f"reach the line: the solved ring temperature is far from T_ref = {t_ref:.1f} K. Pass "
                              f"order= (order m_cold - k sits k FSR red of the cold resonance) or t_ring_k to choose "
                              f"another lock order.", stacklevel=2)

            # Ring temperature (K) whose thermo-optic shift is `shift` (m), relation R1 inverted.
            def t_for_shift(shift):
                # s0 [(T - Tref) + beta ((T - T0)^2 - (Tref - T0)^2)/2] = shift
                if beta == 0.0:
                    return t_ref + shift / s0
                a_ = 0.5 * beta
                b_ = 1.0 - beta * t0
                c_ = -(t_ref + 0.5 * beta * ((t_ref - t0) ** 2 - t0 * t0)) - shift / s0
                # a T^2 + b T + c = 0 written in T - take the root continuous with beta -> 0
                disc = b_ * b_ - 4 * a_ * c_
                if disc < 0.0:                 # no real root (extreme beta) - the linear law as a first guess
                    return t_ref + shift / s0
                return (-b_ + math.sqrt(disc)) / (2 * a_)

            # Delta - x_bias kappa/2 (rad/s) at ring temperature t_ring (K) - zero at the wanted detuning.
            def f_detune(t_ring):
                phi, a_rt, _, k2_thru, k2_drop, trt = optics_at(t_ring, v_bias)
                kappa_i, kappa_e, kappa_d = physics_energy_decay_rates_from_ring(k2_thru, k2_drop, a_rt, trt)
                delta = (phi - _TWO_PI * m_line) / trt
                return delta - 0.5 * x_bias * (kappa_i + kappa_e + kappa_d)

            t_guess = t_for_shift(shift_m)
            lo, hi = t_guess - 30.0, t_guess + 30.0
            if f_detune(lo) * f_detune(hi) > 0:
                raise ValueError("could not bracket the ring temperature for x_bias (check the line and order)")
            t_ring_k = brentq(f_detune, lo, hi, xtol=1e-12, rtol=1e-14, maxiter=200)
        else:
            phi_b = optics_at(t_ring_k, v_bias)[0]
            m_line = int(round(phi_b / _TWO_PI)) if order is None else int(order)

        phi_b, a_b, eta_b, k2_thru_b, k2_drop_b, trt_b = optics_at(t_ring_k, v_bias)
        _, kappa_e, kappa_d = physics_energy_decay_rates_from_ring(k2_thru_b, k2_drop_b, a_b, trt_b)
        detuning_table = np.empty(grid.size)
        loss_table = np.empty(grid.size)
        heat_fraction_table = np.empty(grid.size)
        for i, v in enumerate(grid):
            phi, a_rt, eta, _k2_thru, _k2_drop, trt = optics_at(t_ring_k, v)
            loss_table[i] = -2.0 * math.log(a_rt) / trt
            detuning_table[i] = (phi - _TWO_PI * m_line) / trt
            heat_fraction_table[i] = eta
        use_backscatter = bool(pp.flags.backscatter) if backscatter is None else bool(backscatter)
        g = 0j
        if use_backscatter:
            rb = np.asarray(pp.optics.backscatter_rb)[b, ring]
            if rb.size:
                g = complex(rb[m_line % rb.size]) / trt_b
        meta = {"kind": "plant_params", "world": int(b), "ring": int(ring), "lambda_line_m": float(lambda_line_m),
                "t_ring_k": float(t_ring_k), "order": int(m_line), "v_bias": float(v_bias),
                "x_bias": None if x_bias is None else float(x_bias), "t_rt_s": float(trt_b),
                "junction_model": pp.flags.junction_model, "config_hash": getattr(pp, "config_hash", None)}
        return cls(kappa_e, kappa_d, g, grid, detuning_table, loss_table, heat_fraction_table,
            omega_l=_TWO_PI * C0 / float(lambda_line_m),
                   meta=meta)

    # static quantities
    # delta(V) = w_L - w_r(V) (rad/s).
    def delta(self, v):
        return np.interp(v, self.v_grid, self.delta_tab)

    # intrinsic loss rate kappa_i(V) (1/s).
    def kappa_i(self, v):
        return np.interp(v, self.v_grid, self.kappa_i_tab)

    # heat fraction eta(V) (-).
    def eta(self, v):
        return np.interp(v, self.v_grid, self.eta_tab)

    # total energy decay rate kappa(V) (1/s).
    def kappa(self, v):
        return self.kappa_i(v) + self.kappa_e + self.kappa_d

    # normalized detuning x = 2 Delta/kappa = detuning/HWHM at junction voltage v (compact-model notes, 2.1).
    def x(self, v):
        return 2.0 * self.delta(v) / self.kappa(v)

    # linewidth kappa/(2 pi) (Hz).
    def fwhm_hz(self, v):
        return self.kappa(v) / _TWO_PI

    # photon (energy) lifetime 1/kappa (s).
    # the field decays at kappa/2.
    def tau_p_s(self, v):
        return 1.0 / self.kappa(v)

    # kappa_e/kappa (-).
    def r_e(self, v):
        return self.kappa_e / self.kappa(v)

    # dDelta/dV (rad/s/V) — slope of the piecewise-linear table at v (mean of the two segments on a node).
    def ddelta_dv(self, v):
        return _table_slope(float(v), self.v_grid, self.delta_tab)

    # dkappa_i/dV (1/s/V) — slope of the piecewise-linear table at v.
    def dkappa_i_dv(self, v):
        return _table_slope(float(v), self.v_grid, self.kappa_i_tab)

    # steady-state port powers (W) at the constant junction voltage(s) v (V).
    def steady(self, v, p_in_w=1.0) -> dict:
        v = np.atleast_1d(np.asarray(v, dtype=float))
        s_in = math.sqrt(p_in_w)
        cw_mode_amplitude = np.empty(v.shape, complex)
        ccw_mode_amplitude = np.empty(v.shape, complex)
        for i, vi in enumerate(v):
            cw_mode_amplitude[i], ccw_mode_amplitude[i] = tcmt_steady_nb(
                float(self.delta(vi)), float(self.kappa_i(vi)), self.kappa_e, self.kappa_d, self.g, complex(s_in)
            )
        return port_powers(
            cw_mode_amplitude, ccw_mode_amplitude, s_in, self.kappa_i(v), self.kappa_e, self.kappa_d, self.eta(v)
        )

    # dynamics
    # integrate with the junction voltage v_half (2K+1,) (V), given at the half-step instants t0 + j h/2.
    # Starts in the steady state of v_half[0].
    # h_s — step (s).
    # p_in_w — input power (W).
    # returns a `TcmtTrace` at the K+1 grid points.
    def run(self, v_half, h_s, p_in_w=1.0, t0_s=0.0) -> TcmtTrace:
        v_half = np.ascontiguousarray(np.asarray(v_half, dtype=float))
        if v_half.ndim != 1 or v_half.size < 3 or v_half.size % 2 == 0:
            raise ValueError("v_half must have 2K+1 >= 3 samples")
        n_steps = (v_half.size - 1) // 2
        cw_mode_amplitude = np.empty(n_steps + 1, complex)
        ccw_mode_amplitude = np.empty(n_steps + 1, complex)
        work_delta = np.empty(v_half.size)
        work_kappa_i = np.empty(v_half.size)
        s_in = complex(math.sqrt(p_in_w))
        tcmt_run_tables_nb(
            float(h_s),
            s_in,
            self.kappa_e,
            self.kappa_d,
            self.g,
            v_half,
            self.v_grid,
            self.delta_tab,
            self.kappa_i_tab,
            cw_mode_amplitude,
            ccw_mode_amplitude,
            work_delta,
            work_kappa_i,
        )
        v_j = v_half[::2]
        powers = port_powers(
            cw_mode_amplitude,
            ccw_mode_amplitude,
            s_in,
            work_kappa_i[::2],
            self.kappa_e,
            self.kappa_d,
            self.eta(v_j),
        )
        return TcmtTrace(
            t0_s + h_s * np.arange(n_steps + 1),
            v_j,
            cw_mode_amplitude,
            ccw_mode_amplitude,
            work_delta[::2],
            work_kappa_i[::2],
            powers,
            float(p_in_w),
        )

    # small-signal optical response at the junction bias v_bias (V) (module comments).
    # the port power change per volt of JUNCTION voltage (W/V), complex, at the frequencies f_hz (Hz).
    # Includes the resonance shift dDelta/dV, the loss modulation dkappa_i/dV (unless loss_modulation=False) and the backscatter g.
    def optical_response(self, v_bias, f_hz, *, port="through", p_in_w=1.0, loss_modulation=True):
        return optical_response_rates(float(self.kappa_i(v_bias)), self.kappa_e, self.kappa_d,
                                      float(self.delta(v_bias)), f_hz, ddelta=float(self.ddelta_dv(v_bias)),
                                      dkappa_i=float(self.dkappa_i_dv(v_bias)) if loss_modulation else 0.0,
                                      g=self.g, s_in=math.sqrt(p_in_w), port=port)


# helpers
# derivative of the piecewise-linear interpolant of `tab` at v.
# Uses the segment slopes (no cancellation).
# on a node it is the mean of the two adjacent segments.
# outside the grid it is 0 (the table is end-held there).
def _table_slope(v: float, grid: np.ndarray, tab: np.ndarray) -> float:
    if v < grid[0] or v > grid[-1]:
        return 0.0
    segment = int(np.searchsorted(grid, v, side="right")) - 1
    segment = min(max(segment, 0), grid.size - 2)
    d_table_value_d_voltage = (tab[segment + 1] - tab[segment]) / (grid[segment + 1] - grid[segment])
    node_tolerance = 1e-9 * (grid[-1] - grid[0])
    if abs(v - grid[segment]) <= node_tolerance and segment > 0:
        d_table_value_d_voltage = 0.5 * (
            d_table_value_d_voltage + (tab[segment] - tab[segment - 1]) / (grid[segment] - grid[segment - 1])
        )
    elif abs(v - grid[segment + 1]) <= node_tolerance and segment + 2 < grid.size:
        d_table_value_d_voltage = 0.5 * (
            d_table_value_d_voltage
            + (tab[segment + 2] - tab[segment + 1]) / (grid[segment + 2] - grid[segment + 1])
        )
    return float(d_table_value_d_voltage)
