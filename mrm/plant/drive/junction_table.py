# Build the analytic voltage table from the realized junction and read its tuning slope.
from __future__ import annotations

from numpy.typing import ArrayLike
from numpy.typing import NDArray
from mrm.params.realize import PlantParams
from dataclasses import dataclass
from dataclasses import field
from numba import njit
import numpy as np
from mrm.plant.drive.constants import (
    JUNCTION_GRID_V_MAX, JUNCTION_GRID_V_MIN,
)
from mrm.plant.drive.junction_response import (
    physics_junction_properties,
)
from mrm.plant.drive.packing import (
    packing_ring_parameters,
)
from mrm.plant.drive.registers import (
    packing_junction_table_column, validation_shared_junction_parameter,
)


# junction tables
# Junction table for a full-circumference junction (docs/reference/ARCHITECTURE.md 5.4).
# v_reverse_v (G,) V, increasing, forward negative - dneff (Bt, G) relative to 0 V - alpha_fca_per_m (Bt, G) 1/m, absolute - capacitance_f_per_m (Bt, G) F/m - r_series_ohm_m (Bt, G) ohm*m.
# Bt = 1 for one cross-section, or one row per world.
@dataclass
class JunctionTable:

    v_reverse_v: np.ndarray
    dneff: np.ndarray
    alpha_fca_per_m: np.ndarray
    capacitance_f_per_m: np.ndarray
    r_series_ohm_m: np.ndarray
    method: str = "unknown"
    meta: dict = field(default_factory=dict)

    # validate voltage ordering and the physical domains of all material response columns.
    def __post_init__(
        self: JunctionTable,  # self = device (mixed units) - current junction voltage table - type JunctionTable
    ) -> (
        None  # return = None - store validated, contiguous voltage and material columns - type None
    ):
        g = np.ascontiguousarray(np.asarray(self.v_reverse_v, dtype=np.float64))
        # interpolation requires at least two voltages with strictly increasing order.
        if g.ndim != 1 or g.size < 2 or np.any(np.diff(g) <= 0):
            raise ValueError("v_reverse_v must be a strictly increasing 1-D grid")
        self.v_reverse_v = g


        self.dneff = packing_junction_table_column(g, self.dneff, "dneff")
        self.alpha_fca_per_m = packing_junction_table_column(g, self.alpha_fca_per_m, "alpha_fca_per_m")
        self.capacitance_f_per_m = packing_junction_table_column(g, self.capacitance_f_per_m, "capacitance_f_per_m")
        self.r_series_ohm_m = packing_junction_table_column(g, self.r_series_ohm_m, "r_series_ohm_m")
        # every material and electrical response must be finite across the full voltage grid.
        for name in ("dneff", "alpha_fca_per_m", "capacitance_f_per_m", "r_series_ohm_m"):
            # a nonfinite material column would contaminate every interpolated response in its interval.
            if not np.all(np.isfinite(getattr(self, name))):
                raise ValueError(f"{name}: non-finite values")
        # passive junction loss, capacitance and resistance must stay within their physical ranges.
        if np.any(self.alpha_fca_per_m < 0) or np.any(self.capacitance_f_per_m <= 0) or np.any(self.r_series_ohm_m < 0):
            raise ValueError("need alpha_fca_per_m >= 0 (absolute), capacitance_f_per_m > 0, r_series_ohm_m >= 0")
        if g[0] <= 0.0 <= g[-1]:
            # the schema defines dneff relative to 0 V - an absolute n_eff (~2.5) or an offset table fails here
            d0 = np.array([np.interp(0.0, g, row) for row in self.dneff])
            scale = np.max(np.abs(self.dneff), axis=1)
            # the index-change table must agree with its zero-bias reference within table precision.
            if np.any(np.abs(d0) > 1e-2 * scale + 1e-12):
                raise ValueError(f"dneff must be relative to 0 V (ARCHITECTURE 5.4); dneff(0 V) = {d0}")


    # NumPy convenience over junction_eval - the ring-level table at reverse voltage v (V).
    # v (B, N) or broadcastable - fill and length_m (m) broadcastable to it.
    # returns a dict with dneff, alpha_per_m (1/m), c_f (F), r_s_ohm (ohm) and flags.
    # axes - B = simulated worlds, N = rings or lanes.
    def physics_ring_junction_response(
        self: JunctionTable,  # self = device (mixed units) - current junction voltage table - type JunctionTable
        v: ArrayLike,  # v = V (V) - voltage at the device - type array-like, broadcast to (B,N)
        fill: ArrayLike,  # fill = f (1) - active junction share of the ring circumference - type array-like, broadcast to (B,N)
        length_m: ArrayLike,  # length_m = L (m) - ring circumference - type array-like, broadcast to (B,N)
    ) -> (
        dict  # return = properties (mixed units) - ring index change, loss, capacitance, resistance and clip flags - type dict
    ):
        v2 = np.atleast_2d(np.asarray(v, dtype=np.float64))
        B, N = v2.shape
        outs = [np.zeros((B, N)) for _ in range(4)]
        flags = np.zeros((B, N), np.int8)
        physics_junction_properties(np.ascontiguousarray(v2), self.v_reverse_v, self.dneff, self.alpha_fca_per_m,
                      self.capacitance_f_per_m, self.r_series_ohm_m, packing_ring_parameters(fill, B, N, "fill"),
                      packing_ring_parameters(length_m, B, N, "length_m"), outs[0], outs[1], outs[2], outs[3], flags)
        return {"dneff": outs[0], "alpha_per_m": outs[1], "c_f": outs[2], "r_s_ohm": outs[3], "flags": flags}


# compute the resonance shift from the analytic depletion law.
# Delta_lambda_r = A*((V+V_bi)^m-V_bi^m).
# floor V+V_bi at 1e-6 V - the depletion model excludes forward conduction.
# the configured exponent range is 1/3 to 1/2.
# charge-control derivation gives m=1-m_C, or 1/2 to 2/3 - both conventions agree at 1/2.
@njit(cache=True)
def physics_depletion_wavelength_shift(
    v: float,  # v = V (V) - voltage at the device - type float scalar
    shift_amp_m: float,  # shift_amp_m = A_lambda (m/V^m) - depletion-law shift coefficient - type float scalar
    v_bi: float,  # v_bi = V_bi (V) - built-in depletion potential - type float scalar
    m: float,  # m = m_dep (1) - depletion voltage exponent - type float scalar
) -> (
    float  # return = delta_lambda (m) - resonance wavelength shift relative to zero bias - type float scalar
):
    # the external reverse voltage adds to the built-in depletion potential.
    # x is reverse bias plus built-in junction potential in volts.
    x = v + v_bi
    # floor the effective potential to keep fractional powers real under forward bias.
    if x < 1e-6:
        x = 1e-6
    # subtract the zero-bias response so the shift is measured from the unpowered ring.
    return shift_amp_m * (x ** m - v_bi ** m)


# Analytic depletion table on the junction grid, for a full-circumference junction.
# dneff(V)   = (n_g/lambda) * dlambda(V)       with dlambda from depletion_shift_m (Delta lambda = lambda/n_g * dneff, full circumference - compact-model notes section 5.2)
# C'(V)      = c0' * (1 + V/V_bi)^(-m_cap),     m_cap = 1 - m by default, so that dlambda/dV is proportional to C(V) (charge control, notes section 5.3)
# alpha(V)   = alpha0 - (4 pi q/lambda) * dneff(V), floored at 0  (loss ratio q = lambda dalpha/(4 pi dn), notes section 5.4, q ~ 0.06 derived from Nedeljkovic 2011)
# r_s'(V)    = r_series_ohm_m (constant)
# shift_amp_m - A for the FULL circumference (a ring fit gives A_fit/fill).
# units SI.
# axes - G = voltage grid points.
def assembly_analytic_junction_table(
    *,
    shift_amp_m: float,  # shift_amp_m = A_lambda (m/V^m) - depletion-law shift coefficient - type float scalar
    v_bi_v: float,  # v_bi_v = V_bi (V) - built-in depletion potential - type float scalar
    m: float = 0.5,  # m = m_dep (1) - depletion voltage exponent - type float scalar
    lambda_m: float,  # lambda_m = lambda (m) - reference resonance wavelength - type float scalar
    n_g: float,  # n_g = n_g (1) - ring group index - type float scalar
    c0_f_per_m: float,  # c0_f_per_m = C_0_prime (F/m) - zero-bias capacitance per active length - type float scalar
    alpha0_per_m: float,  # alpha0_per_m = alpha_0 (1/m) - zero-bias absorption in the active junction - type float scalar
    loss_ratio_q: float,  # loss_ratio_q = q (1) - loss-to-index coupling ratio - type float scalar
    r_series_ohm_m: float,  # r_series_ohm_m = R_prime (ohm m) - junction resistance times active length - type float scalar
    m_cap: float | None = None,  # m_cap = m_C (1) - capacitance-law exponent - type float scalar or None
    v_grid: NDArray[np.float64] | None = None,  # v_grid = V_g (V) - strictly increasing reverse-bias voltage grid - type float64 ndarray, shape (G,) or None
) -> (
    JunctionTable  # return = table (mixed units) - voltage grid with index change, absorption, capacitance and resistance columns - type JunctionTable
):
    # the supported depletion profiles have exponents from one third through two thirds.
    if not (1.0 / 3.0 - 1e-12 <= m <= 2.0 / 3.0 + 1e-12):
        raise ValueError("m must be in [1/3, 2/3] (contract [1/3, 1/2]; charge control [1/2, 2/3])")
    # 451 points = 10 mV spacing (design choice - linear-interpolation error of the sqrt law below 1e-4 relative)
    g = (np.linspace(JUNCTION_GRID_V_MIN, JUNCTION_GRID_V_MAX, 451) if v_grid is None
         else np.asarray(v_grid, dtype=np.float64))
    # every grid point needs positive effective potential for the fractional power law.
    if np.any(g + v_bi_v <= 0.0):
        raise ValueError("grid reaches V <= -V_bi (forward conduction)")
    # differentiating the depletion charge gives the complementary capacitance exponent.
    mc = 1.0 - m if m_cap is None else m_cap
    dl = shift_amp_m * ((g + v_bi_v) ** m - v_bi_v ** m)
    dneff = n_g / lambda_m * dl
    cap = c0_f_per_m * (1.0 + g / v_bi_v) ** (-mc)
    # convert index change to free-carrier loss and floor absorption at zero.
    alpha = np.maximum(alpha0_per_m - 4.0 * np.pi * loss_ratio_q / lambda_m * dneff, 0.0)
    return JunctionTable(g, dneff, alpha, cap, np.full(g.shape, float(r_series_ohm_m)), method="analytic",
                         meta={"shift_amp_m": shift_amp_m, "v_bi_v": v_bi_v, "m": m, "m_cap": mc,
                               "lambda_m": lambda_m, "n_g": n_g, "loss_ratio_q": loss_ratio_q})


# Analytic table from the ring-level schema keys (schema ring.junction.*).
# the runtime scales the table by fill f and length L (junction_eval_row), so the full-circumference values are A_full   = eff0 * V_bi^(1 - m) / (m f)       from eff0 = d(dlambda)/dV at 0 V = A m V_bi^(m - 1) (ring)
# c0'      = C_ring(0)/(f L),   r_s' = R_s,ring * f L,   alpha0_full = alpha_fca,ring(0 V)/f
# and junction_eval_row reproduces eff0, C_ring(0), R_s,ring and alpha_fca,ring at 0 V exactly.
# loss modulation - give loss_ratio_q (notes section 5.4 - 0.06 derived, range 0.03..0.15), or dqi_dv_frac_per_v with the ring's total intrinsic loss alpha_i_total_per_m, converted by dQi/Qi/dV = -d(alpha_ring)/dV / alpha_i and d(alpha_ring)/dV = -(4 pi q / lambda) (n_g/lambda) eff0  ->  q = dqi * alpha_i * lambda^2 / (4 pi n_g eff0).
# units SI (eff0 in m/V, C in F, alpha in 1/m).
# axes - G = voltage grid points.
def assembly_junction_table_from_ring(
    *,
    eff_at_0v_m_per_v: float,  # eff_at_0v_m_per_v = dlambda/dV (m/V) - zero-bias ring tuning slope - type float scalar
    v_bi_v: float,  # v_bi_v = V_bi (V) - built-in depletion potential - type float scalar
    m: float,  # m = m_dep (1) - depletion voltage exponent - type float scalar
    fill_fraction: float,  # fill_fraction = f (1) - active junction share of the ring circumference - type float scalar
    ring_length_m: float,  # ring_length_m = L (m) - ring circumference - type float scalar
    lambda_m: float,  # lambda_m = lambda (m) - reference resonance wavelength - type float scalar
    n_g: float,  # n_g = n_g (1) - ring group index - type float scalar
    capacitance_at_0v_f: float,  # capacitance_at_0v_f = C_0 (F) - measured zero-bias ring capacitance - type float scalar
    series_resistance_ohm: float,  # series_resistance_ohm = R_s (ohm) - measured ring series resistance - type float scalar
    alpha_fca_ring_per_m: float,  # alpha_fca_ring_per_m = alpha_FCA (1/m) - ring-average free-carrier absorption at zero bias - type float scalar
    loss_ratio_q: float | None = None,  # loss_ratio_q = q (1) - loss-to-index coupling ratio - type float scalar or None
    dqi_dv_frac_per_v: float | None = None,  # dqi_dv_frac_per_v = dlnQ_i/dV (1/V) - fractional intrinsic quality-factor tuning slope - type float scalar or None
    alpha_i_total_per_m: float | None = None,  # alpha_i_total_per_m = alpha_i (1/m) - total intrinsic ring loss - type float scalar or None
    m_cap: float | None = None,  # m_cap = m_C (1) - capacitance-law exponent - type float scalar or None
    v_grid: NDArray[np.float64] | None = None,  # v_grid = V_g (V) - strictly increasing reverse-bias voltage grid - type float64 ndarray, shape (G,) or None
) -> (
    JunctionTable  # return = table (mixed units) - voltage grid with index change, absorption, capacitance and resistance columns - type JunctionTable
):
    # active junction length must fit inside the ring circumference.
    if not 0.0 < fill_fraction <= 1.0:
        raise ValueError("fill_fraction must be in (0, 1]")
    # infer the loss-to-index ratio when the measured ratio is absent.
    if loss_ratio_q is None:
        # that conversion needs both the intrinsic-loss slope and its reference loss.
        if dqi_dv_frac_per_v is None or alpha_i_total_per_m is None:
            raise ValueError("give loss_ratio_q, or dqi_dv_frac_per_v together with alpha_i_total_per_m")
        # convert fractional loss slope to absolute loss slope and divide by the index slope.
        loss_ratio_q = dqi_dv_frac_per_v * alpha_i_total_per_m * lambda_m ** 2 / (4 * np.pi * n_g * eff_at_0v_m_per_v)
    # divide lumped capacitance by active length and multiply lumped resistance by that length.
    fl = fill_fraction * ring_length_m
    return assembly_analytic_junction_table(
        shift_amp_m=eff_at_0v_m_per_v * v_bi_v ** (1.0 - m) / (m * fill_fraction), v_bi_v=v_bi_v, m=m,
        lambda_m=lambda_m, n_g=n_g, c0_f_per_m=capacitance_at_0v_f / fl,
        alpha0_per_m=alpha_fca_ring_per_m / fill_fraction, loss_ratio_q=float(loss_ratio_q),
        r_series_ohm_m=series_resistance_ohm * fl, m_cap=m_cap, v_grid=v_grid)


# the junction table the runtime uses (junction_eval_row), built from PlantParams.junction and optics.
# build one voltage table per world from its ring parameters.
# the table holds the carrier-induced index change dneff(V) of the junction, which does not depend on the ring's wavelength.
# eff_at_0v (a resonance shift per volt, measured on LIGHTMATTER_2025) is converted with the bank-mean lambda_res_cold / n_g.
# so a ring at another line shifts by (lambda/n_g)_ring / (lambda/n_g)_mean x eff_at_0v (about +-0.6 % across a 2.8 THz bank).
# alpha_fca_per_m (from realize - the ring FCA at the reference bias bias_ref_v) is moved to its 0 V value
# through the loss law alpha(V) = alpha(0) - (4 pi q/lambda) dneff(V).
# Without a loss budget (alpha_fca nan)
# the table has no FCA and no loss modulation.
# q is junction.loss_ratio_q, else derived from dqi_dv_frac_per_v with alpha_i, else 0.
# the per-length capacitance c' = C/(f L) and r_s' = R_s f L use the world's mean over the rings.
# the ring
# length L varies slightly with the sampled n_g at a fixed FSR, so ring k then gets C = c' f L_k, proportional
# to its length - the physics of a junction along the ring.
# raises if eff_at_0v / fill or fill differ between the rings of a world beyond `rtol`, or c', r_s' by more than 1 % - a per-world table cannot hold per-ring junction physics (no preset varies them).
def assembly_junction_table_from_plant(
    pp: PlantParams,  # pp = device (mixed units) - realized plant parameters - type PlantParams
    *,
    rtol: float = 1e-9,  # rtol = epsilon_rel (1) - maximum relative spread allowed within each device - type float scalar
) -> (
    JunctionTable  # return = table (mixed units) - voltage grid with index change, absorption, capacitance and resistance columns - type JunctionTable
):
    j, o = pp.junction, pp.optics
    B = int(pp.batch)

    fill = validation_shared_junction_parameter("fill_fraction", j.fill_fraction, rtol)
    # divide ring tuning efficiency by active fill to recover the full-length response.
    eff_per_fill = validation_shared_junction_parameter("eff_at_0v / fill", np.asarray(j.eff_at_0v_m_per_v) / np.asarray(j.fill_fraction), rtol)
    length = np.asarray(o.length_m, float)
    c_per_len = validation_shared_junction_parameter("capacitance / (fill length)", np.asarray(j.capacitance_at_0v_f) / (j.fill_fraction * length),
                        1e-2)
    rs_len = validation_shared_junction_parameter("series resistance * fill length", np.asarray(j.series_resistance_ohm) * j.fill_fraction * length,
                     1e-2)
    # flatten per-world material parameters before building one voltage table per device.
    vbi = np.asarray(j.v_bi_v, float).reshape(-1)
    m = np.asarray(j.depletion_exponent, float).reshape(-1)
    v_ref = np.asarray(o.bias_ref_v, float).reshape(-1)
    lam = np.mean(np.asarray(o.lambda_res_cold_m, float), axis=1)
    ng = np.mean(np.asarray(o.n_g, float), axis=1)
    a_fca = np.asarray(o.alpha_fca_per_m, float)
    # retain the measured loss-to-index ratio wherever the parameter set supplies one.
    q_given = np.asarray(j.loss_ratio_q, float).reshape(-1)
    dqi = np.asarray(j.dqi_dv_frac_per_v, float)
    rows = []
    # use each world's junction properties to build its own voltage response.
    for b in range(B):
        f, L1 = float(fill[b]), 1.0     # tables are per unit length - c' = C/(f L), r_s' = R_s f L
        a_full = eff_per_fill[b] * vbi[b] ** (1.0 - m[b]) / m[b]          # A_full = eff0 V_bi^(1-m)/(m f)
        # a measured loss-to-index ratio takes priority over an inferred ratio.
        if np.isfinite(q_given[b]):
            q = float(q_given[b])
        # infer the ratio only when both bias sensitivity and reference absorption are available.
        elif np.any(dqi[b] != 0.0) and np.all(np.isfinite(a_fca[b])):
            # restore the ring-level tuning slope before converting the quality-factor slope.
            eff0 = eff_per_fill[b] * f
            q = float(np.mean(dqi[b]) * np.mean(np.asarray(o.alpha_i_per_m)[b]) * lam[b] ** 2
                      / (4.0 * np.pi * ng[b] * eff0))
        else:
            # use zero bias-dependent loss when neither measurement identifies its slope.
            q = 0.0
        # use the mean measured ring absorption as the loss reference for this world.
        alpha_ref = float(np.mean(a_fca[b])) if np.all(np.isfinite(a_fca[b])) else 0.0
        # alpha_full(0) from the ring FCA at the reference bias - alpha(V) = alpha(0) - (4 pi q/lambda) dneff(V)
        dneff_ref = ng[b] / lam[b] * a_full * ((v_ref[b] + vbi[b]) ** m[b] - vbi[b] ** m[b])
        alpha0_full = alpha_ref / f + 4.0 * np.pi * q / lam[b] * dneff_ref
        rows.append(assembly_analytic_junction_table(
            shift_amp_m=float(a_full), v_bi_v=float(vbi[b]), m=float(m[b]), lambda_m=float(lam[b]), n_g=float(ng[b]),
            c0_f_per_m=float(c_per_len[b]) * L1, alpha0_per_m=float(alpha0_full), loss_ratio_q=q,
            r_series_ohm_m=float(rs_len[b])))
    g = rows[0].v_reverse_v
    return JunctionTable(g, np.stack([r.dneff[0] for r in rows]), np.stack([r.alpha_fca_per_m[0] for r in rows]),
                         np.stack([r.capacitance_f_per_m[0] for r in rows]),
                         np.stack([r.r_series_ohm_m[0] for r in rows]), method="analytic",
                         meta={"rows": "per world", "source": "PlantParams.junction (analytic)"})


# Report-only derived efficiency dlambda/dV (m/V) at reverse voltage v - (lambda/n_g)*fill*d(dneff)/dV.
# Central difference over +-dv (V).
def physics_junction_tuning_efficiency(
    table: JunctionTable,  # table = table (mixed units) - voltage-dependent junction properties - type JunctionTable
    v: ArrayLike,  # v = V (V) - voltage at the device - type array-like, scalar or shape matching the voltage sweep
    fill: float,  # fill = f (1) - active junction share of the ring circumference - type float scalar
    lambda_m: float,  # lambda_m = lambda (m) - reference resonance wavelength - type float scalar
    n_g: float,  # n_g = n_g (1) - ring group index - type float scalar
    row: int = 0,  # row = b (1) - world row in the junction table - type int scalar
    dv: float = 1e-3,  # dv = delta_V (V) - voltage offset on either side of the evaluation point - type float scalar
) -> (
    np.float64 | NDArray[np.float64]  # return = dlambda/dV (m/V) - local resonance tuning slope - type float64 scalar or float64 ndarray, shape broadcast from sweep inputs
):
    v = np.asarray(v, dtype=np.float64)
    # difference the two neighboring index values to estimate the local wavelength tuning slope.
    hi = np.interp(v + dv, table.v_reverse_v, table.dneff[row])
    # interpolate the index shift one voltage increment below the operating point.
    lo = np.interp(v - dv, table.v_reverse_v, table.dneff[row])
    # the chain rule converts the centered index slope to a wavelength slope using fill times lambda over group index.
    return lambda_m / n_g * fill * (hi - lo) / (2 * dv)


# Report-only derived relative Q_i change per volt (1/V) at reverse voltage v.
# dQ_i/Q_i/dV = -fill * d(alpha_fca)/dV / alpha_i, since Q_i is proportional to 1/alpha_i (compact-model notes section 5.4).
# alpha_i_total_per_m is the ring's total intrinsic loss at v (1/m).
# Central difference over +-dv (V).
def physics_fractional_quality_factor_slope(
    table: JunctionTable,  # table = table (mixed units) - voltage-dependent junction properties - type JunctionTable
    v: ArrayLike,  # v = V (V) - voltage at the device - type array-like, scalar or shape matching the voltage sweep
    fill: float,  # fill = f (1) - active junction share of the ring circumference - type float scalar
    alpha_i_total_per_m: ArrayLike,  # alpha_i_total_per_m = alpha_i (1/m) - total intrinsic ring loss - type array-like, scalar or shape matching the voltage sweep
    row: int = 0,  # row = b (1) - world row in the junction table - type int scalar
    dv: float = 1e-3,  # dv = delta_V (V) - voltage offset on either side of the evaluation point - type float scalar
) -> (
    np.float64 | NDArray[np.float64]  # return = dlnQ_i/dV (1/V) - local fractional intrinsic quality-factor slope - type float64 scalar or float64 ndarray, shape broadcast from sweep inputs
):
    v = np.asarray(v, dtype=np.float64)
    # difference the two neighboring absorption values to estimate the fractional quality-factor slope.
    hi = np.interp(v + dv, table.v_reverse_v, table.alpha_fca_per_m[row])
    # interpolate the absorption coefficient one voltage increment below the operating point.
    lo = np.interp(v - dv, table.v_reverse_v, table.alpha_fca_per_m[row])
    # the fractional quality-factor slope is minus the active loss slope divided by total intrinsic loss.
    return -fill * (hi - lo) / (2 * dv) / np.asarray(alpha_i_total_per_m, dtype=np.float64)
