# resolve the optical field of one ring during a short data waveform.
# the control plant assumes the field settles within each microsecond tick.
# waveform mode instead uses picosecond steps to resolve photon lifetime and junction edges.
# it supports eye diagrams, EO bandwidth, and LUT generation.
# it is not run at each control tick.
# `RingTCMT.assembly_from_plant_params` builds the same ring as the static plant.
# `solver_field_trace` integrates a supplied junction-voltage waveform.
# `physics_optical_response` computes the small-signal response per volt at the junction.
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
# `_physics_mode_step` uses a Simpson estimate of the integrated rate and a forcing correction.
# the step is exact to rounding for constant rates.
# time-varying rates give observed fourth-order convergence in the reference checks.
# half-step voltage samples provide start, midpoint, and end rates.
# small-signal power response combines positive and negative sidebands of the linearized field equation.
# `physics_closed_form_optical_response` checks pure resonance modulation without backscatter.
# see docs/research/03_mrm_compact_models.md for derivations.
# public waveform quantities use SI.
# compiled kernels also run with JIT disabled.
from __future__ import annotations

import math
import warnings
from collections.abc import Callable
from dataclasses import dataclass, field
from functools import partial
from typing import Any

import numpy as np
from numpy.typing import ArrayLike

from mrm.params.device_relations.tuning_curve import solver_ring_rise_from_shift
from mrm.units import C0
from mrm.waveform.propagation import helper_interpolate_optical_rates, solver_time_dependent_ring_fields, solver_voltage_driven_ring_fields, solver_steady_ring_fields

__all__ = [
    "solver_steady_ring_fields", "solver_time_dependent_ring_fields", "helper_interpolate_optical_rates", "solver_voltage_driven_ring_fields",
    "RingTCMT", "TcmtTrace", "physics_port_powers", "physics_optical_response_from_rates", "physics_closed_form_optical_response",
]

_TWO_PI = 2.0 * math.pi


# outputs
# convert TCMT stored-mode amplitudes to port powers and energies.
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
def physics_port_powers(
    a1: ArrayLike,  # a1 = a_cw (sqrt(J)) - clockwise mode amplitude - type ArrayLike complex scalar or array
    a2: ArrayLike,  # a2 = a_ccw (sqrt(J)) - counter-clockwise mode amplitude - type ArrayLike complex scalar or array of the shape of a1
    s_in: complex,  # s_in = s_in (sqrt(W)) - incoming travelling field - type complex scalar
    kappa_i: ArrayLike,  # kappa_i = kappa_i (1/s) - intrinsic energy decay - type ArrayLike scalar or array aligned with a1
    kappa_e: float,  # kappa_e = kappa_e (1/s) - leakage to the bus - type float scalar
    kappa_d: float,  # kappa_d = kappa_d (1/s) - leakage to the drop guide - type float scalar
    eta: ArrayLike = 1.0,  # eta = eta (1) - absorbed fraction of intrinsic loss - type ArrayLike scalar or array aligned with a1
) -> dict:  # return = powers (W and J) - port powers thru, drop, refl, add, loss and abs, and stored energies u_cw and u_ccw - type dict
    a1 = np.asarray(a1)
    a2 = np.asarray(a2)
    # the stored energy of each traveling mode is its squared amplitude.
    cw_energy_j = np.abs(a1) ** 2
    # U_ccw = |a_ccw|^2 is the counter-clockwise stored energy.
    ccw_energy_j = np.abs(a2) ** 2
    # P_loss = kappa_i*(|a_cw|^2+|a_ccw|^2) is the total intrinsic loss.
    intrinsic_loss_power_w = np.asarray(kappa_i) * (cw_energy_j + ccw_energy_j)
    # each port power is the squared magnitude of its output amplitude, and eta of the loss becomes heat.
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
def physics_optical_response_from_rates(
    kappa_i: float,  # kappa_i = kappa_i (1/s) - intrinsic energy decay rate at the operating point - type float scalar
    kappa_e: float,  # kappa_e = kappa_e (1/s) - energy leakage rate into the bus - type float scalar
    kappa_d: float,  # kappa_d = kappa_d (1/s) - energy leakage rate into the drop waveguide - type float scalar
    delta: float,  # delta = Delta (rad/s) - laser minus resonance angular frequency at the operating point - type float scalar
    f_hz: ArrayLike,  # f_hz = f (Hz) - modulation frequencies - type ArrayLike of length n_f
    *,
    ddelta: float = 1.0,  # ddelta = dDelta/du (rad/s per unit of u) - detuning change per unit perturbation - type float scalar
    dkappa_i: float = 0.0,  # dkappa_i = dkappa_i/du (1/s per unit of u) - intrinsic loss change per unit perturbation - type float scalar
    g: complex = 0j,  # g = g (rad/s) - complex backscatter coupling between the traveling fields - type complex scalar
    s_in: complex = 1.0,  # s_in = s_in (sqrt(W)) - incident bus field amplitude - type complex scalar
    port: str = "through",  # port = port (1) - "through", "drop" or "refl" - type str scalar
) -> np.ndarray:  # return = H (W per unit of u) - complex small-signal port power change at each frequency - type complex array of length n_f
    frequencies = np.atleast_1d(np.asarray(f_hz, dtype=float))
    # lambda = -(i Delta + kappa/2) is the field evolution rate shared by both traveling modes.
    mode_growth_rate = -(1j * delta + 0.5 * (kappa_i + kappa_e + kappa_d))
    backscatter_rate = complex(g)
    # the response is linearized about the steady clockwise and counterclockwise amplitudes.
    steady_cw_mode_amplitude, steady_ccw_mode_amplitude = solver_steady_ring_fields(
        float(delta), float(kappa_i), float(kappa_e), float(kappa_d), backscatter_rate, complex(s_in)
    )
    # forcing vector f = -(i Delta' + kappa_i'/2) a0
    cw_perturbation_drive = (
        -(1j * ddelta + 0.5 * dkappa_i) * steady_cw_mode_amplitude
    )
    # the counterclockwise forcing uses the same factor on the steady counterclockwise amplitude.
    ccw_perturbation_drive = -(1j * ddelta + 0.5 * dkappa_i) * steady_ccw_mode_amplitude
    # port power P = P0 + 2 Re(k_port da_mode)
    if port == "through":
        # the through field s_in - i sqrt(kappa_e) a_cw observes the clockwise mode.
        steady_through_field = s_in - 1j * math.sqrt(kappa_e) * steady_cw_mode_amplitude
        # through power |s_through|^2 linearizes with k = conj(s_through) (-i sqrt(kappa_e)).
        power_linearization_coefficient, observed_mode_index = (
            np.conj(steady_through_field) * (-1j * math.sqrt(kappa_e)),
            0,
        )
    # the drop port observes the clockwise mode.
    elif port == "drop":
        # drop power kappa_d |a_cw|^2 linearizes with k = kappa_d conj(a_cw).
        power_linearization_coefficient, observed_mode_index = kappa_d * np.conj(steady_cw_mode_amplitude), 0
    # the reflected port observes the counterclockwise mode.
    elif port == "refl":
        # reflected power kappa_e |a_ccw|^2 linearizes with k = kappa_e conj(a_ccw).
        power_linearization_coefficient, observed_mode_index = kappa_e * np.conj(steady_ccw_mode_amplitude), 1
    else:
        # other port names have no linearization here.
        raise ValueError("port must be 'through', 'drop' or 'refl'")
    # |g|^2 enters the determinant of the coupled-mode resolvent.
    backscatter_rate_magnitude_squared = abs(backscatter_rate) ** 2

    # s = i 2 pi f places the frequencies on the imaginary axis.
    s = 1j * _TWO_PI * frequencies
    # For a real modulation the power variation is twice the real part of the field variation times the conjugate steady field. Its Fourier coefficient therefore combines the two sidebands.
    return power_linearization_coefficient * _physics_coupled_mode_response(
        s, mode_growth_rate, backscatter_rate, backscatter_rate_magnitude_squared,
        cw_perturbation_drive, ccw_perturbation_drive, observed_mode_index,
    ) + np.conj(
        power_linearization_coefficient * _physics_coupled_mode_response(
            -s, mode_growth_rate, backscatter_rate, backscatter_rate_magnitude_squared,
            cw_perturbation_drive, ccw_perturbation_drive, observed_mode_index,
        )
    )


# response of the observed mode amplitude to the perturbation drive at the Laplace variables s.
# the linearized amplitude change da obeys d(da)/dt = M da + f u with M = [[lam, -i g], [-i g*, lam]].
def _physics_coupled_mode_response(
    s: np.ndarray,  # s = s (1/s) - Laplace variable at each frequency - type complex array of length n_f
    mode_growth_rate: complex,  # mode_growth_rate = lam (1/s) - field evolution rate -(i Delta + kappa/2) shared by both traveling modes - type complex scalar
    backscatter_rate: complex,  # backscatter_rate = g (rad/s) - complex backscatter coupling between the traveling fields - type complex scalar
    backscatter_rate_magnitude_squared: float,  # backscatter_rate_magnitude_squared = |g|^2 (rad^2/s^2) - squared backscatter magnitude - type float scalar
    cw_perturbation_drive: complex,  # cw_perturbation_drive = f_cw (sqrt(J)/s per unit of u) - clockwise forcing -(i Delta' + kappa_i'/2) a0_cw - type complex scalar
    ccw_perturbation_drive: complex,  # ccw_perturbation_drive = f_ccw (sqrt(J)/s per unit of u) - counterclockwise forcing -(i Delta' + kappa_i'/2) a0_ccw - type complex scalar
    observed_mode_index: int,  # observed_mode_index = mode (1) - 0 for the clockwise mode, 1 for the counterclockwise mode - type int scalar
) -> np.ndarray:  # return = da (sqrt(J) per unit of u) - observed mode amplitude response at each s - type complex array of length n_f
    # (sI - M)^{-1} f with M = [[lam, -i g], [-i g*, lam]] - det = (s - lam)^2 + |g|^2
    laplace_minus_growth_rate = s - mode_growth_rate
    # det = (s - lam)^2 + |g|^2 is the determinant of sI - M.
    coupled_mode_determinant = (
        laplace_minus_growth_rate * laplace_minus_growth_rate + backscatter_rate_magnitude_squared
    )
    # the first resolvent row gives the clockwise mode.
    if observed_mode_index == 0:
        # da_cw = ((s - lam) f_cw - i g f_ccw)/det.
        return (
            laplace_minus_growth_rate * cw_perturbation_drive
            - 1j * backscatter_rate * ccw_perturbation_drive
        ) / coupled_mode_determinant
    # the second resolvent row gives the counterclockwise mode.
    # da_ccw = (-i g* f_cw + (s - lam) f_ccw)/det.
    return (
        -1j * backscatter_rate.conjugate() * cw_perturbation_drive
        + laplace_minus_growth_rate * ccw_perturbation_drive
    ) / coupled_mode_determinant


# closed-form optical response of compact-model notes section 5.6, per unit input power and per unit resonance modulation delta w_r (rad/s) —
# H(s) = -(dT/dDelta) (1 + s/(kappa_i + kappa_d)) w_n^2/(s^2 + kappa s + w_n^2), w_n^2 = kappa^2/4 + Delta^2,  dT/dDelta = 2 Delta kappa_e (kappa_i + kappa_d)/w_n^4.
# Pure resonance modulation, no backscatter (Sacher & Poon 2008. Karimelahi & Sheikholeslami 2016).
# s = i 2 pi f (complex array).
def physics_closed_form_optical_response(
    s: ArrayLike,  # s = s (1/s) - Laplace variable i 2 pi f - type ArrayLike complex scalar or array
    kappa_i: float,  # kappa_i = kappa_i (1/s) - intrinsic energy decay rate - type float scalar
    kappa_e: float,  # kappa_e = kappa_e (1/s) - energy leakage rate into the bus - type float scalar
    kappa_d: float,  # kappa_d = kappa_d (1/s) - energy leakage rate into the drop waveguide - type float scalar
    delta: float,  # delta = Delta (rad/s) - laser minus resonance angular frequency - type float scalar
) -> np.ndarray:  # return = H (1 per rad/s) - through power response per unit input power and resonance modulation - type complex array of the shape of s
    s = np.asarray(s, dtype=complex)
    # kappa = kappa_i + kappa_e + kappa_d is the total energy decay rate.
    total_decay_rate = kappa_i + kappa_e + kappa_d
    # w_n^2 = kappa^2/4 + Delta^2.
    natural_frequency_squared = 0.25 * total_decay_rate * total_decay_rate + delta * delta
    # dT/dDelta = 2 Delta kappa_e (kappa_i + kappa_d)/w_n^4.
    d_through_power_fraction_d_detuning = (
        2.0 * delta * kappa_e * (kappa_i + kappa_d) / (natural_frequency_squared * natural_frequency_squared)
    )
    # H(s) = -(dT/dDelta) (1 + s/(kappa_i + kappa_d)) w_n^2/(s^2 + kappa s + w_n^2).
    return (
        -d_through_power_fraction_d_detuning
        * (1.0 + s / (kappa_i + kappa_d))
        * natural_frequency_squared
        / (s * s + total_decay_rate * s + natural_frequency_squared)
    )


# ring model
# result of `RingTCMT.solver_field_trace` — grid times t_s (K+1,) (s), mode amplitudes a1, a2 (J^0.5), the junction voltage v_j (V) and the rates delta (rad/s) and kappa_i (1/s) at the grid points, the port powers (W) of `physics_port_powers` and the input power p_in_w (W).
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

    # convert the ring tables to contiguous float arrays and check their grid, shapes and rates.
    def __post_init__(
        self: RingTCMT,  # self = ring (mixed units) - coupling rates and junction-voltage tables given to the constructor - type RingTCMT
    ) -> None:  # return = None - store contiguous float tables or raise ValueError - type None
        self.v_grid = np.ascontiguousarray(np.asarray(self.v_grid, dtype=float))
        grid = self.v_grid
        # interpolation needs a one-dimensional strictly increasing voltage grid.
        if grid.ndim != 1 or grid.size < 2 or np.any(np.diff(grid) <= 0):
            raise ValueError("v_grid must be strictly increasing")
        # each table is either a constant or one value per grid voltage.
        for name in ("delta_tab", "kappa_i_tab", "eta_tab"):
            arr = np.asarray(getattr(self, name), dtype=float)
            # a scalar table is constant across the grid.
            if arr.ndim == 0:
                arr = np.full(grid.shape, float(arr))
            # a table must hold one finite value per grid voltage.
            if arr.shape != grid.shape or not np.all(np.isfinite(arr)):
                raise ValueError(f"{name} must be finite with the shape of v_grid")
            setattr(self, name, np.ascontiguousarray(arr))
        # reject negative decay rates and a bus rate that is not positive.
        if np.any(self.kappa_i_tab < 0) or not (self.kappa_e > 0) or not (self.kappa_d >= 0):
            raise ValueError("need kappa_i >= 0, kappa_e > 0, kappa_d >= 0")
        self.kappa_e = float(self.kappa_e)
        self.kappa_d = float(self.kappa_d)
        self.g = complex(self.g)

    # constructors
    # linear tables — Delta(V) = delta_bias + ddelta_dv (V - v_bias) and kappa_i(V) = kappa_i + dkappa_i_dv (V - v_bias) (floored at 0).
    # for analytic checks.
    # physical rings come from `assembly_from_plant_params`.
    @classmethod
    def assembly_from_rates(
        cls: type[RingTCMT],  # cls = ring_type (1) - class used to construct the ring - type type[RingTCMT]
        kappa_i: float,  # kappa_i = kappa_i (1/s) - intrinsic energy decay rate at v_bias - type float scalar
        kappa_e: float,  # kappa_e = kappa_e (1/s) - energy leakage rate into the bus - type float scalar
        kappa_d: float,  # kappa_d = kappa_d (1/s) - energy leakage rate into the drop waveguide - type float scalar
        delta_bias: float,  # delta_bias = Delta(V_bias) (rad/s) - laser minus resonance angular frequency at v_bias - type float scalar
        *,
        v_bias: float = 0.0,  # v_bias = V_bias (V) - junction voltage at which the given rates apply - type float scalar
        ddelta_dv: float = 0.0,  # ddelta_dv = dDelta/dV (rad/s/V) - detuning slope - type float scalar
        dkappa_i_dv: float = 0.0,  # dkappa_i_dv = dkappa_i/dV (1/s/V) - intrinsic loss slope - type float scalar
        g: complex = 0j,  # g = g (rad/s) - complex backscatter coupling between the traveling fields - type complex scalar
        eta: float = 1.0,  # eta = eta (1) - heat fraction of the intrinsic loss - type float scalar
        v_span: tuple[float, float] = (-0.5, 4.0),  # v_span = (V_min, V_max) (V) - voltage range of the tables - type tuple of two floats
        n_grid: int = 451,  # n_grid = G (1) - number of table voltages - type int scalar
    ) -> "RingTCMT":  # return = ring (mixed units) - ring with linear detuning and loss tables - type RingTCMT
        voltages = np.linspace(float(v_span[0]), float(v_span[1]), int(n_grid))
        # Delta(V) = delta_bias + ddelta_dv (V - v_bias).
        detuning = delta_bias + ddelta_dv * (voltages - v_bias)
        # kappa_i(V) = kappa_i + dkappa_i_dv (V - v_bias), floored at zero loss.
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
    # the selected order's backscatter amplitude divided by round-trip time couples the two circulating fields.
    # zero amplitude gives independent clockwise and counterclockwise fields on the same calculation path.
    @classmethod
    def assembly_from_plant_params(
        cls: type[RingTCMT],  # cls = ring_type (1) - class used to construct the ring - type type[RingTCMT]
        pp: Any,  # pp = parameters (mixed units) - realized optics, thermal, junction, layout and laser parameters - type PlantParams record
        b: int = 0,  # b = b (1) - world index - type int scalar
        ring: int = 0,  # ring = ring (1) - ring index within the world - type int scalar
        *,
        v_bias: float,  # v_bias = V_bias (V) - reverse junction bias at which coupler rates are held - type float scalar
        x_bias: float | None = None,  # x_bias = 2 Delta/kappa (1) - target normalized detuning at v_bias, or None when t_ring_k is given - type float scalar or None
        t_ring_k: float | None = None,  # t_ring_k = T_ring (K) - ring temperature, or None to solve it from x_bias - type float scalar or None
        t_heater_k: float | None = None,  # t_heater_k = T_heater (K) - heater temperature, or None to use the ring temperature - type float scalar or None
        line: int | None = None,  # line = line (1) - laser line index, or None for the ring's assigned line - type int scalar or None
        lambda_line_m: float | None = None,  # lambda_line_m = lambda_line (m) - laser wavelength, or None to read it from the line - type float scalar or None
        v_grid: ArrayLike | None = None,  # v_grid = V_grid (V) - table voltages, or None for the plant junction grid - type ArrayLike of length G or None
        order: int | None = None,  # order = m (1) - resonance order, or None for the default order choice - type int scalar or None
    ) -> "RingTCMT":  # return = ring (mixed units) - ring rates and junction-voltage tables at one laser line - type RingTCMT
        from scipy.optimize import brentq

        from mrm.plant import phase
        from mrm.plant.optics import physics_energy_decay_rates_from_ring

        phase_params = phase.PhaseParams.packing_ring_phase_parameters(pp)
        ring_rows = phase_params.ring[b]                 # (N, N_RP) - the phase-model parameters of world b
        table_row = phase_params.helper_junction_table_row(b)            # row of the junction table for world b
        n_rings = ring_rows.shape[0]
        # without an explicit wavelength, read the frequency of the selected laser line.
        if lambda_line_m is None:
            # the ring's assigned line applies unless the caller chooses one.
            line_idx = int(pp.layout.ring_to_line[ring]) if line is None else int(line)
            lambda_line_m = C0 / float(np.asarray(pp.laser.line_freq_hz)[b, line_idx])  # lambda = c0/f
        lam_lines = np.array([float(lambda_line_m)])     # one line - (L,) = (1,)
        # the plant junction grid applies unless the caller supplies table voltages.
        grid = phase_params.grid if v_grid is None else np.asarray(v_grid, dtype=float)

        # optics of the selected ring at one ring temperature and junction voltage, with the heater temperature of this call.
        ring_optics_at = partial(_physics_ring_optics_at, phase_params=phase_params, ring_rows=ring_rows,
                                 table_row=table_row, lam_lines=lam_lines, n_rings=n_rings, ring=ring,
                                 t_heater_k=t_heater_k)

        # a ring temperature and a target detuning cannot both fix the operating point.
        if t_ring_k is not None and x_bias is not None:
            raise ValueError("give either t_ring_k or x_bias, not both")
        # x_bias solves for the temperature that would hold that detuning.
        if t_ring_k is None:
            # one of the two must fix the operating point.
            if x_bias is None:
                raise ValueError("give t_ring_k or x_bias")
            # the lock order is by default the order of the cold resonance (n_eff L = m lambda_res, relation R3 - the convention of mrm.control.models.resonance_detuning_m) - phi = 2 pi m at the line once the comb is shifted by lambda_line - lambda_res.
            # `order` selects another one - order m_cold - k sits k cold FSRs red of lambda_res.
            # first guess - relation R1 inverted for the shift that brings the chosen order to the line.
            t_ref = ring_rows[ring, phase.RING_PARAMETER_COLUMN_REFERENCE_TEMPERATURE]
            s0, beta, t0 = ring_rows[ring, phase.RING_PARAMETER_COLUMN_THERMAL_TUNING_SLOPE], ring_rows[ring, phase.RING_PARAMETER_COLUMN_RELATIVE_THERMAL_TUNING_CURVATURE], ring_rows[ring, phase.RING_PARAMETER_COLUMN_TUNING_EXPANSION_TEMPERATURE]
            lambda_res = ring_rows[ring, phase.RING_PARAMETER_COLUMN_COLD_RESONANCE_WAVELENGTH]
            # m_cold = round(n_eff L/lambda_res) is the cold resonance order.
            m_cold = int(round(ring_rows[ring, phase.RING_PARAMETER_COLUMN_EFFECTIVE_INDEX] * ring_rows[ring, phase.RING_PARAMETER_COLUMN_ROUND_TRIP_LENGTH] / lambda_res))
            # the cold order is the lock order unless `order` selects another.
            m_line = m_cold if order is None else int(order)
            # FSR = lambda_res^2/(n_g L) in metres.
            fsr_m = lambda_res * lambda_res / (ring_rows[ring, phase.RING_PARAMETER_COLUMN_GROUP_INDEX] * ring_rows[ring, phase.RING_PARAMETER_COLUMN_ROUND_TRIP_LENGTH])
            shift_m = float(lambda_line_m) - lambda_res - (m_cold - m_line) * fsr_m    # comb shift needed (m)
            # warn if reaching the default order requires a shift outside -0.5 to 1.5 FSR.
            if order is None and not -0.5 <= shift_m / fsr_m <= 1.5:
                # report the shift in nm and in FSR so the caller can choose another order.
                warnings.warn(f"RingTCMT.assembly_from_plant_params: the cold-resonance order {m_cold} of ring {ring} (world "
                              f"{b}) needs a comb shift of {shift_m * 1e9:.2f} nm ({shift_m / fsr_m:.2f} FSR) to "
                              f"reach the line: the solved ring temperature is far from T_ref = {t_ref:.1f} K. Pass "
                              f"order= (order m_cold - k sits k FSR red of the cold resonance) or t_ring_k to choose "
                              f"another lock order.", stacklevel=2)

            # detuning error at v_bias for the selected order and target detuning.
            detuning_error = partial(_physics_detuning_error, ring_optics_at=ring_optics_at, v_bias=v_bias,
                                     m_line=m_line, x_bias=x_bias)

            # bracket the root 30 K either side of the first guess.
            try:
                # Invert the integrated tuning slope about the cold temperature. The common solver retains small shifts and the linear limit.
                rise_k = solver_ring_rise_from_shift(shift_m, s0_m_per_k=s0, beta_per_k=beta, t_ref_k=t0, t_base_k=t_ref)
            except ValueError:
                # The approximate comb shift may lie beyond the tuning curve. The linear estimate gives the full phase equation one more bracket to try.
                rise_k = shift_m / s0
            # the first guess adds the solved temperature rise to the reference temperature.
            t_guess = t_ref + float(rise_k)
            lo, hi = t_guess - 30.0, t_guess + 30.0
            # brentq needs opposite signs at the ends of the bracket.
            if detuning_error(lo) * detuning_error(hi) > 0:
                raise ValueError("could not bracket the ring temperature for x_bias (check the line and order)")
            t_ring_k = brentq(detuning_error, lo, hi, xtol=1e-12, rtol=1e-14, maxiter=200)
        else:
            # with explicit temperature, choose the order nearest the line.
            phi_b = ring_optics_at(t_ring_k, v_bias)[0]
            # round(phi/(2 pi)) is the nearest order unless `order` overrides it.
            m_line = int(round(phi_b / _TWO_PI)) if order is None else int(order)

        # coupler rates are held at their bias values.
        phi_b, a_b, eta_b, k2_thru_b, k2_drop_b, trt_b = ring_optics_at(t_ring_k, v_bias)
        _, kappa_e, kappa_d = physics_energy_decay_rates_from_ring(k2_thru_b, k2_drop_b, a_b, trt_b)
        detuning_table = np.empty(grid.size)
        loss_table = np.empty(grid.size)
        heat_fraction_table = np.empty(grid.size)
        # intrinsic loss and heat fraction are tabulated across v_grid.
        for i, v in enumerate(grid):
            phi, a_rt, eta, _k2_thru, _k2_drop, trt = ring_optics_at(t_ring_k, v)
            # kappa_i = -2 ln(a)/t_rt converts the round-trip field amplitude to an energy decay rate.
            loss_table[i] = -2.0 * math.log(a_rt) / trt
            detuning_table[i] = (phi - _TWO_PI * m_line) / trt  # Delta = (phi - 2 pi m)/t_rt
            heat_fraction_table[i] = eta
        rb = np.asarray(pp.optics.backscatter_rb)[b, ring]
        # The selected resonance order sets the coupling between the counter-propagating fields, in radians per second.
        g = complex(rb[m_line % rb.size]) / trt_b if rb.size else 0j
        # record the provenance, storing x_bias only when it set the temperature.
        meta = {"kind": "plant_params", "world": int(b), "ring": int(ring), "lambda_line_m": float(lambda_line_m),
                "t_ring_k": float(t_ring_k), "order": int(m_line), "v_bias": float(v_bias),
                "x_bias": None if x_bias is None else float(x_bias), "t_rt_s": float(trt_b),
                "junction_model": pp.flags.junction_model, "config_hash": getattr(pp, "config_hash", None)}
        # omega_L = 2 pi c0/lambda_line is the laser angular frequency.
        return cls(kappa_e, kappa_d, g, grid, detuning_table, loss_table, heat_fraction_table,
            omega_l=_TWO_PI * C0 / float(lambda_line_m),
                   meta=meta)

    # static quantities
    # delta(V) = w_L - w_r(V) (rad/s).
    def physics_detuning(
        self: RingTCMT,  # self = ring (mixed units) - rates and junction-voltage tables of one ring - type RingTCMT
        v: ArrayLike,  # v = V (V) - reverse junction voltage - type ArrayLike scalar or array
    ) -> float | np.ndarray:  # return = Delta (rad/s) - laser minus resonance angular frequency at each voltage - type float scalar or float array of the shape of v
        # linear interpolation in the table, holding the end values outside the grid.
        return np.interp(v, self.v_grid, self.delta_tab)

    # intrinsic loss rate kappa_i(V) (1/s).
    def physics_intrinsic_loss_rate(
        self: RingTCMT,  # self = ring (mixed units) - rates and junction-voltage tables of one ring - type RingTCMT
        v: ArrayLike,  # v = V (V) - reverse junction voltage - type ArrayLike scalar or array
    ) -> float | np.ndarray:  # return = kappa_i (1/s) - intrinsic energy decay rate at each voltage - type float scalar or float array of the shape of v
        # linear interpolation in the table, holding the end values outside the grid.
        return np.interp(v, self.v_grid, self.kappa_i_tab)

    # heat fraction eta(V) (-).
    def physics_heat_fraction(
        self: RingTCMT,  # self = ring (mixed units) - rates and junction-voltage tables of one ring - type RingTCMT
        v: ArrayLike,  # v = V (V) - reverse junction voltage - type ArrayLike scalar or array
    ) -> float | np.ndarray:  # return = eta (1) - heat fraction of the intrinsic loss at each voltage - type float scalar or float array of the shape of v
        # linear interpolation in the table, holding the end values outside the grid.
        return np.interp(v, self.v_grid, self.eta_tab)

    # total energy decay rate kappa(V) (1/s).
    def physics_total_decay_rate(
        self: RingTCMT,  # self = ring (mixed units) - rates and junction-voltage tables of one ring - type RingTCMT
        v: ArrayLike,  # v = V (V) - reverse junction voltage - type ArrayLike scalar or array
    ) -> float | np.ndarray:  # return = kappa (1/s) - total energy decay rate at each voltage - type float scalar or float array of the shape of v
        # kappa = kappa_i(V) + kappa_e + kappa_d.
        return self.physics_intrinsic_loss_rate(v) + self.kappa_e + self.kappa_d

    # normalized detuning x = 2 Delta/kappa = detuning/HWHM at junction voltage v (compact-model notes, 2.1).
    def physics_normalized_detuning(
        self: RingTCMT,  # self = ring (mixed units) - rates and junction-voltage tables of one ring - type RingTCMT
        v: ArrayLike,  # v = V (V) - reverse junction voltage - type ArrayLike scalar or array
    ) -> float | np.ndarray:  # return = x (1) - detuning in half-widths at each voltage - type float scalar or float array of the shape of v
        # x = 2 Delta/kappa divides the detuning by the half-width kappa/2.
        return 2.0 * self.physics_detuning(v) / self.physics_total_decay_rate(v)

    # linewidth kappa/(2 pi) (Hz).
    def physics_linewidth(
        self: RingTCMT,  # self = ring (mixed units) - rates and junction-voltage tables of one ring - type RingTCMT
        v: ArrayLike,  # v = V (V) - reverse junction voltage - type ArrayLike scalar or array
    ) -> float | np.ndarray:  # return = FWHM (Hz) - optical linewidth at each voltage - type float scalar or float array of the shape of v
        # the full width in Hz is the energy decay rate divided by 2 pi.
        return self.physics_total_decay_rate(v) / _TWO_PI

    # photon (energy) lifetime 1/kappa (s).
    # the field decays at kappa/2.
    def physics_photon_lifetime(
        self: RingTCMT,  # self = ring (mixed units) - rates and junction-voltage tables of one ring - type RingTCMT
        v: ArrayLike,  # v = V (V) - reverse junction voltage - type ArrayLike scalar or array
    ) -> float | np.ndarray:  # return = tau_p (s) - photon energy lifetime at each voltage - type float scalar or float array of the shape of v
        # the energy lifetime is the inverse of the energy decay rate.
        return 1.0 / self.physics_total_decay_rate(v)

    # kappa_e/kappa (-).
    def physics_bus_decay_share(
        self: RingTCMT,  # self = ring (mixed units) - rates and junction-voltage tables of one ring - type RingTCMT
        v: ArrayLike,  # v = V (V) - reverse junction voltage - type ArrayLike scalar or array
    ) -> float | np.ndarray:  # return = r_e (1) - bus share kappa_e/kappa of the total decay at each voltage - type float scalar or float array of the shape of v
        # r_e = kappa_e/kappa.
        return self.kappa_e / self.physics_total_decay_rate(v)

    # dDelta/dV (rad/s/V) — slope of the piecewise-linear table at v (mean of the two segments on a node).
    def physics_detuning_slope(
        self: RingTCMT,  # self = ring (mixed units) - rates and junction-voltage tables of one ring - type RingTCMT
        v: float,  # v = V (V) - reverse junction voltage - type float scalar
    ) -> float:  # return = dDelta/dV (rad/s/V) - detuning table slope at v - type float scalar
        # differentiate the piecewise-linear detuning table at v.
        return _helper_table_slope(float(v), self.v_grid, self.delta_tab)

    # dkappa_i/dV (1/s/V) — slope of the piecewise-linear table at v.
    def physics_intrinsic_loss_slope(
        self: RingTCMT,  # self = ring (mixed units) - rates and junction-voltage tables of one ring - type RingTCMT
        v: float,  # v = V (V) - reverse junction voltage - type float scalar
    ) -> float:  # return = dkappa_i/dV (1/s/V) - intrinsic loss table slope at v - type float scalar
        # differentiate the piecewise-linear intrinsic loss table at v.
        return _helper_table_slope(float(v), self.v_grid, self.kappa_i_tab)

    # steady-state port powers (W) at the constant junction voltage(s) v (V).
    def physics_steady_port_powers(
        self: RingTCMT,  # self = ring (mixed units) - rates and junction-voltage tables of one ring - type RingTCMT
        v: ArrayLike,  # v = V (V) - constant reverse junction voltages - type ArrayLike scalar or array
        p_in_w: float = 1.0,  # p_in_w = P_in (W) - optical power at the ring input port - type float scalar
    ) -> dict:  # return = powers (W and J) - physics_port_powers entries at each voltage - type dict
        v = np.atleast_1d(np.asarray(v, dtype=float))
        # s_in = sqrt(P_in) is the input field amplitude in sqrt(W).
        s_in = math.sqrt(p_in_w)
        cw_mode_amplitude = np.empty(v.shape, complex)
        ccw_mode_amplitude = np.empty(v.shape, complex)
        # solve the steady fields from the interpolated rates at each voltage.
        for i, vi in enumerate(v):
            cw_mode_amplitude[i], ccw_mode_amplitude[i] = solver_steady_ring_fields(
                float(self.physics_detuning(vi)), float(self.physics_intrinsic_loss_rate(vi)), self.kappa_e, self.kappa_d, self.g, complex(s_in)
            )
        # convert the steady amplitudes with the loss and heat tables at the same voltages.
        return physics_port_powers(
            cw_mode_amplitude, ccw_mode_amplitude, s_in, self.physics_intrinsic_loss_rate(v), self.kappa_e, self.kappa_d, self.physics_heat_fraction(v)
        )

    # dynamics
    # integrate with the junction voltage v_half (2K+1,) (V), given at the half-step instants t0 + j h/2.
    # Starts in the steady state of v_half[0].
    # h_s — step (s).
    # p_in_w — input power (W).
    # returns a `TcmtTrace` at the K+1 grid points.
    def solver_field_trace(
        self: RingTCMT,  # self = ring (mixed units) - rates and junction-voltage tables of one ring - type RingTCMT
        v_half: ArrayLike,  # v_half = V (V) - junction voltage at each half step - type ArrayLike of length 2K+1 for K integration steps
        h_s: float,  # h_s = h (s) - integration step duration - type float scalar
        p_in_w: float = 1.0,  # p_in_w = P_in (W) - optical power at the ring input port - type float scalar
        t0_s: float = 0.0,  # t0_s = t_0 (s) - time of the first grid point - type float scalar
    ) -> TcmtTrace:  # return = trace (mixed units) - times, voltages, fields, rates and port powers at the K+1 grid points - type TcmtTrace
        v_half = np.ascontiguousarray(np.asarray(v_half, dtype=float))
        # the half-step grid needs an odd count of at least three samples.
        if v_half.ndim != 1 or v_half.size < 3 or v_half.size % 2 == 0:
            raise ValueError("v_half must have 2K+1 >= 3 samples")
        # 2K+1 half-step samples bound K full steps.
        n_steps = (v_half.size - 1) // 2
        cw_mode_amplitude = np.empty(n_steps + 1, complex)
        ccw_mode_amplitude = np.empty(n_steps + 1, complex)
        # the work arrays receive Delta and kappa_i on the half-step grid.
        work_delta = np.empty(v_half.size)
        work_kappa_i = np.empty(v_half.size)
        # s_in = sqrt(P_in) is the input field amplitude in sqrt(W).
        s_in = complex(math.sqrt(p_in_w))
        solver_voltage_driven_ring_fields(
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
        # even half-step samples coincide with the full-step grid points.
        v_j = v_half[::2]
        powers = physics_port_powers(
            cw_mode_amplitude,
            ccw_mode_amplitude,
            s_in,
            work_kappa_i[::2],
            self.kappa_e,
            self.kappa_d,
            self.physics_heat_fraction(v_j),
        )
        # grid point k sits at t0 + k h.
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
    def physics_optical_response(
        self: RingTCMT,  # self = ring (mixed units) - rates and junction-voltage tables of one ring - type RingTCMT
        v_bias: float,  # v_bias = V_bias (V) - reverse junction bias - type float scalar
        f_hz: ArrayLike,  # f_hz = f (Hz) - modulation frequencies - type ArrayLike of length n_f
        *,
        port: str = "through",  # port = port (1) - "through", "drop" or "refl" - type str scalar
        p_in_w: float = 1.0,  # p_in_w = P_in (W) - optical power at the ring input port - type float scalar
        loss_modulation: bool = True,  # loss_modulation = flag (1) - include dkappa_i/dV in the perturbation - type bool scalar
    ) -> np.ndarray:  # return = H (W/V) - complex port power change per volt of junction voltage at each frequency - type complex array of length n_f
        # linearize at the bias rates with the table slopes as the perturbation, dropping dkappa_i/dV when loss modulation is off.
        return physics_optical_response_from_rates(float(self.physics_intrinsic_loss_rate(v_bias)), self.kappa_e, self.kappa_d,
                                      float(self.physics_detuning(v_bias)), f_hz, ddelta=float(self.physics_detuning_slope(v_bias)),
                                      dkappa_i=float(self.physics_intrinsic_loss_slope(v_bias)) if loss_modulation else 0.0,
                                      g=self.g, s_in=math.sqrt(p_in_w), port=port)


# (phi (rad), a, eta, K^2 through, K^2 drop, t_rt (s)) of ring `ring` at ring temperature t_ring (K) and junction voltage v (V).
# evaluate_ring_optical_inputs computes two NRZ levels.
# both are set to v, and level 0 is returned.
# axes - N = rings in the world, N_RP = phase-model parameter columns.
def _physics_ring_optics_at(
    t_ring: float,  # t_ring = T_ring (K) - ring temperature - type float scalar
    v: float,  # v = V (V) - junction voltage applied to both NRZ levels - type float scalar
    *,
    phase_params: Any,  # phase_params = phase (mixed units) - packed ring phase parameters and junction tables - type PhaseParams record
    ring_rows: np.ndarray,  # ring_rows = rows (mixed units) - phase-model parameters of the selected world - type float array of shape (N, N_RP)
    table_row: int,  # table_row = row (1) - junction table row of the selected world - type int scalar
    lam_lines: np.ndarray,  # lam_lines = lambda_line (m) - the one laser wavelength - type float array of length 1
    n_rings: int,  # n_rings = N (1) - number of rings in the world - type int scalar
    ring: int,  # ring = ring (1) - ring index within the world - type int scalar
    t_heater_k: float | None,  # t_heater_k = T_heater (K) - heater temperature, or None to use the ring temperature - type float scalar or None
) -> tuple[
    float,  # return[0] = phi (rad) - round-trip phase - type float scalar
    float,  # return[1] = a (1) - round-trip field amplitude - type float scalar
    float,  # return[2] = eta (1) - heat fraction of the intrinsic loss - type float scalar
    float,  # return[3] = K_th^2 (1) - through-coupler power fraction - type float scalar
    float,  # return[4] = K_dr^2 (1) - drop-coupler power fraction - type float scalar
    float,  # return[5] = t_rt (s) - round-trip group delay - type float scalar
]:
    from mrm.plant import phase

    out = {k: np.zeros((n_rings, 1))
           for k in ("phi0", "phi1", "a0", "a1", "eta0", "eta1", "k2t", "k2d", "trt")}
    shift, c_j, r_s = np.zeros((n_rings, 2)), np.zeros((n_rings, 2)), np.zeros((n_rings, 2))
    flags = np.zeros(n_rings, np.int8)
    t_ring_arr = np.full(n_rings, float(t_ring))
    # heater temperature defaults to ring temperature.
    t_heater_arr = np.full(n_rings, float(t_ring if t_heater_k is None else t_heater_k))
    v_arr = np.full(n_rings, float(v))
    phase.physics_evaluate_ring_optical_inputs(ring_rows, lam_lines, t_ring_arr, t_heater_arr, v_arr, v_arr, phase_params.grid,
                          phase_params.dneff[table_row], phase_params.alpha_fca[table_row],
                          phase_params.capacitance[table_row], phase_params.r_series[table_row],
                          out["phi0"], out["phi1"], out["a0"], out["a1"], out["eta0"], out["eta1"],
                          out["k2t"], out["k2d"], out["trt"], shift, c_j, r_s, flags)
    # level 0 of the selected ring holds the values at voltage v.
    return (
        out["phi0"][ring, 0],
        out["a0"][ring, 0],
        out["eta0"][ring, 0],
        out["k2t"][ring, 0],
        out["k2d"][ring, 0],
        out["trt"][ring, 0],
    )


# Delta - x_bias kappa/2 (rad/s) at ring temperature t_ring (K) - zero at the wanted detuning.
def _physics_detuning_error(
    t_ring: float,  # t_ring = T_ring (K) - trial ring temperature - type float scalar
    *,
    ring_optics_at: Callable[[float, float], tuple[float, float, float, float, float, float]],  # ring_optics_at = optics (mixed units) - round-trip phase, amplitude, heat fraction, coupler fractions and delay at a ring temperature and voltage - type Callable returning a tuple of six floats
    v_bias: float,  # v_bias = V_bias (V) - reverse junction bias - type float scalar
    m_line: int,  # m_line = m (1) - selected resonance order - type int scalar
    x_bias: float,  # x_bias = 2 Delta/kappa (1) - target normalized detuning at v_bias - type float scalar
) -> float:  # return = Delta - x_bias kappa/2 (rad/s) - detuning error at v_bias - type float scalar
    from mrm.plant.optics import physics_energy_decay_rates_from_ring

    phi, a_rt, _, k2_thru, k2_drop, trt = ring_optics_at(t_ring, v_bias)
    kappa_i, kappa_e, kappa_d = physics_energy_decay_rates_from_ring(k2_thru, k2_drop, a_rt, trt)
    # Delta = (phi - 2 pi m)/t_rt for the selected order m.
    delta = (phi - _TWO_PI * m_line) / trt
    # the error vanishes at Delta = x_bias kappa/2.
    return delta - 0.5 * x_bias * (kappa_i + kappa_e + kappa_d)


# helpers
# derivative of the piecewise-linear interpolant of `tab` at v.
# Uses the segment slopes (no cancellation).
# on a node it is the mean of the two adjacent segments.
# outside the grid it is 0 (the table is end-held there).
def _helper_table_slope(
    v: float,  # v = V (V) - junction voltage - type float scalar
    grid: np.ndarray,  # grid = V_grid (V) - increasing table voltages - type float array of length G
    tab: np.ndarray,  # tab = y(V_grid) (table units) - tabulated value at each grid voltage - type float array of length G
) -> float:  # return = dy/dV (table units per V) - slope of the piecewise-linear interpolant at v - type float scalar
    # the end-held table is flat outside the grid.
    if v < grid[0] or v > grid[-1]:
        return 0.0
    # segment is the grid interval that contains v, kept inside the table.
    segment = int(np.searchsorted(grid, v, side="right")) - 1
    segment = min(max(segment, 0), grid.size - 2)
    # slope of the containing segment.
    d_table_value_d_voltage = (tab[segment + 1] - tab[segment]) / (grid[segment + 1] - grid[segment])
    # v within this distance of a grid voltage counts as lying on that node.
    node_tolerance = 1e-9 * (grid[-1] - grid[0])
    # on the left node of the segment, use the mean with the segment below.
    if abs(v - grid[segment]) <= node_tolerance and segment > 0:
        # mean of the two adjacent segment slopes.
        d_table_value_d_voltage = 0.5 * (
            d_table_value_d_voltage + (tab[segment] - tab[segment - 1]) / (grid[segment] - grid[segment - 1])
        )
    # on the right node of the segment, use the mean with the segment above.
    elif abs(v - grid[segment + 1]) <= node_tolerance and segment + 2 < grid.size:
        # mean of the two adjacent segment slopes.
        d_table_value_d_voltage = 0.5 * (
            d_table_value_d_voltage
            + (tab[segment + 2] - tab[segment + 1]) / (grid[segment + 2] - grid[segment + 1])
        )
    return float(d_table_value_d_voltage)
