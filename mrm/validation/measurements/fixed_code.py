# Sweep ambient temperature at one fixed heater drive and follow the loop-open relOMA branch of one ring.
from __future__ import annotations

import math

import functools
from collections.abc import Callable
import numpy as np
from scipy import optimize
from mrm.plant import phase
from mrm.units import T0_K

from mrm.validation.measurements.buffers import _helper_refine_argmax
from mrm.validation.measurements.spectrum import _solver_relax
from mrm.validation.measurements.static_ring import StaticRing


# (u(T), relOMA(T)) on the grid at base temperature tb (K), cached.
# _physics_fixed_code_open_loop binds the ring, grid, NRZ levels, data heat and cache, and varies the base temperature.
# axes - M = ring-temperature grid points, L = probe wavelengths.
def _physics_balance_at_base(
    r: StaticRing,  # r = ring (mixed units) - selected ring with its optics, thermal gains and driver - type StaticRing
    lam: float,  # lam = lambda (m) - laser wavelength at the ring's line - type float scalar
    tg: np.ndarray,  # tg = T_ring (K) - ring-temperature grid - type float64 ndarray, shape (M,)
    o: dict,  # o = optics (mixed units) - StaticRing.physics_optics on the grid, fractions shape (M, L) - type dict
    loss_depends_on_heater: bool,  # loss_depends_on_heater = heater loss (1) - d ln alpha / dT_heater is nonzero, so the optics are recomputed - type bool scalar
    p_in_w: float,  # p_in_w = P_in (W) - own-line power at the ring - type float scalar
    v_lo: float,  # v_lo = V_0 (V) - reverse bias of NRZ level 0 - type float scalar
    v_hi: float,  # v_hi = V_1 (V) - reverse bias of NRZ level 1 - type float scalar
    p_j: float,  # p_j = P_j (W) - junction heat from data - type float scalar
    p_d: float,  # p_d = P_d (W) - driver heat from data - type float scalar
    bal: dict,  # bal = cache (mixed units) - (u, relOMA) already solved, keyed by base temperature in K - type dict
    tb: float,  # tb = T_base (K) - base temperature - type float scalar
) -> tuple[
    np.ndarray,  # return[0] = u (drive units) - required drive on the grid - type float64 ndarray, shape (M,)
    np.ndarray,  # return[1] = relOMA (1) - relOMA on the grid - type float64 ndarray, shape (M,)
]:
    # each base temperature is solved once.
    if tb not in bal:
        kw = dict(t_base=tb, p_in_w=p_in_w, v_lo=v_lo, v_hi=v_hi, p_j=p_j, p_d=p_d)
        # heater-dependent loss needs physics_state_grid - otherwise the cached optics suffice.
        st = r.physics_state_grid(lam, tg, **kw) if loss_depends_on_heater else r.physics_heat_balance(o, tg, **kw)
        # keep u(T) and relOMA(T).
        bal[tb] = (st["u"][:, 0], st["reloma"][:, 0])
    # a cached balance is returned without solving it again.
    return bal[tb]


# relOMA, ring temperature and edge flag against ambient at the fixed drive u0 (one sweep direction).
# _physics_fixed_code_open_loop binds the cached balance, ambients and grid, and varies the drive and direction.
# axes - A = ambient steps, M = ring-temperature grid points.
def _physics_fixed_drive_curve(
    balance_at_base: Callable[[float], tuple[np.ndarray, np.ndarray]],  # balance_at_base = balance (mixed units) - (u, relOMA) on the grid at a base temperature in K, each shape (M,) - type Callable
    temps: np.ndarray,  # temps = T_amb (K) - ambient steps of the sweep - type float64 ndarray, shape (A,)
    tg: np.ndarray,  # tg = T_ring (K) - ring-temperature grid - type float64 ndarray, shape (M,)
    u0: float,  # u0 = u_0 (drive units) - fixed heater drive - type float scalar
    direction_: str,  # direction_ = direction (1) - up sweeps from cold, down from hot - type str scalar
) -> tuple[
    np.ndarray,  # return[0] = relOMA (1) - relOMA at each ambient, NaN where heat balance has no root on the grid - type float64 ndarray, shape (A,)
    np.ndarray,  # return[1] = T_ring (K) - ring temperature at each solved ambient, NaN elsewhere - type float64 ndarray, shape (A,)
    np.ndarray,  # return[2] = edge (1) - the walk reached a grid edge without a root - type bool ndarray, shape (A,)
]:
    # y is relOMA at each ambient step.
    y = np.zeros(temps.size)
    tr = np.zeros(temps.size)
    edge = np.zeros(temps.size, bool)
    # `up` visits the ambients from cold, `down` from hot.
    order = np.arange(temps.size) if direction_ == "up" else np.arange(temps.size)[::-1]
    # the walk starts at the cold grid edge going up and the hot edge going down.
    i_prev = 0.0 if direction_ == "up" else float(tg.size - 1)
    idx = np.arange(tg.size, dtype=float)
    # quasi-static branch continuation along the sweep.
    for j in order:
        # u is the required drive and om relOMA on the grid at this ambient.
        u, om = balance_at_base(temps[j])
        # the root of u_0 - u(T), continued from the previous ambient's index.
        tr[j], i_prev, edge[j] = _solver_relax(tg, u0 - u, i_prev)
        # At an edge there is no equilibrium on this grid. Keep its index to continue the walk at the next ambient.
        if edge[j]:
            tr[j] = math.nan
            y[j] = math.nan
        else:
            # Interpolate the optical reading at the equilibrium between neighboring temperature samples.
            y[j] = float(np.interp(i_prev, idx, om))
    # every ambient of the sweep has been visited.
    return (
        y,
        tr,
        edge,
    )


# Ambient (degC) of the relOMA peak of the swept curve at drive u0.
# axes - A = ambient steps.
def _physics_peak_ambient(
    u0: float,  # u0 = u_0 (drive units) - fixed heater drive - type float scalar
    fixed_drive_curve: Callable[[float, str], tuple[np.ndarray, np.ndarray, np.ndarray]],  # fixed_drive_curve = curve (mixed units) - relOMA, ring temperature in K and edge flag at each ambient for a drive and direction, each shape (A,) - type Callable
    temps: np.ndarray,  # temps = T_amb (K) - ambient steps of the sweep - type float64 ndarray, shape (A,)
    direction: str,  # direction = direction (1) - up sweeps from cold, down from hot - type str scalar
) -> float:  # return = T_peak (degC) - ambient of the relOMA peak - type float scalar
    # y is relOMA at each ambient of the swept curve.
    y, _, _ = fixed_drive_curve(u0, direction)
    # A drive with no solved ambient cannot supply a temperature for peak alignment.
    if not np.any(np.isfinite(y)):
        return math.nan
    # k is the fractional ambient index of the largest solved optical reading.
    k = _helper_refine_argmax(y, int(np.nanargmax(y)))
    # the ambient at that index, converted from K to degC.
    return float(np.interp(k, np.arange(temps.size), temps)) - T0_K


# Ambient (degC) of the relOMA peak at drive u0 minus the aligned peak ambient align_peak_c (degC).
# its root is the loop-open drive of _physics_fixed_code_open_loop.
# axes - A = ambient steps.
def _physics_peak_ambient_offset(
    u0: float,  # u0 = u_0 (drive units) - fixed heater drive - type float scalar
    fixed_drive_curve: Callable[[float, str], tuple[np.ndarray, np.ndarray, np.ndarray]],  # fixed_drive_curve = curve (mixed units) - relOMA, ring temperature in K and edge flag at each ambient for a drive and direction, each shape (A,) - type Callable
    temps: np.ndarray,  # temps = T_amb (K) - ambient steps of the sweep - type float64 ndarray, shape (A,)
    direction: str,  # direction = direction (1) - up sweeps from cold, down from hot - type str scalar
    align_peak_c: float,  # align_peak_c = T_peak (degC) - ambient at which the swept relOMA peak is placed - type float scalar
) -> float:  # return = offset (K) - peak ambient minus align_peak_c - type float scalar
    # the offset vanishes when the swept relOMA peak sits at align_peak_c.
    return _physics_peak_ambient(u0, fixed_drive_curve, temps, direction) - align_peak_c


# Drive that puts the resonance on the line at ambient tc (degC), without self-heating.
def _physics_drive_on_line(
    tc: float,  # tc = T_amb (degC) - ambient - type float scalar
    r: StaticRing,  # r = ring (mixed units) - selected ring with its DC thermal gains and heater driver - type StaticRing
    t_r: float,  # t_r = T_r (K) - resonance temperature on the line at the mean junction bias - type float scalar
    p_j: float,  # p_j = P_j (W) - junction heat from data - type float scalar
    p_d: float,  # p_d = P_d (W) - driver heat from data - type float scalar
) -> float:  # return = u (drive units) - drive that puts the resonance on the line - type float scalar
    # tb is the ambient in K.
    tb = tc + T0_K
    # P_h = (T_r - T_b - Z_jr P_j - Z_dr P_d) / Z_hr puts the ring at T_r without self-heating.
    p_h = (t_r - tb - r.z["jr"] * p_j - r.z["dr"] * p_d) / r.z["hr"]
    # invert the driver law with the heater resistor at T_b + Z_hh P_h + Z_jh P_j + Z_dh P_d.
    return float(r.physics_u_from_power(p_h, tb + r.z["hh"] * p_h + r.z["jh"] * p_j + r.z["dh"] * p_d))


# Loop-open relOMA against ambient at one fixed heater drive (VAL-5 - the loop-open map).
# the loop-open code is unpublished, so the drive is chosen such that the relOMA peak of the swept curve sits at `align_peak_c` (degC).
# the ambient sweeps from t_lo_c to t_hi_c (degC) in steps of step_k (K), quasi-statically with branch continuation (`up` - from cold, `down` - from hot).
# Laser at the line, NRZ at the datapath swing around bias_v (V), own-line power p_in_w (W).
# returns the drive u0, the curve (temps_c, reloma, t_ring_k, edge), the peak position, the opposite-direction branch and the hysteresis window (degC) where the two branches differ.
# axes - A = ambient steps, M = ring-temperature grid points.
def _physics_fixed_code_open_loop(
    r: StaticRing,  # r = ring (mixed units) - selected ring with its optics, thermal gains, driver and datapath swing - type StaticRing
    *,
    bias_v: float,  # bias_v = V_bias (V) - DC bias of the NRZ levels - type float scalar
    p_in_w: float,  # p_in_w = P_in (W) - own-line power at the ring - type float scalar
    align_peak_c: float,  # align_peak_c = T_peak (degC) - ambient at which the swept relOMA peak is placed - type float scalar
    t_lo_c: float = 0.0,  # t_lo_c = T_lo (degC) - first ambient of the sweep - type float scalar
    t_hi_c: float = 105.0,  # t_hi_c = T_hi (degC) - last ambient of the sweep - type float scalar
    step_k: float = 0.25,  # step_k = step (K) - ambient step - type float scalar
    direction: str = "up",  # direction = direction (1) - up sweeps from cold, down from hot - type str scalar
    n_grid: int = 4801,  # n_grid = samples (1) - ring-temperature grid points - type int scalar
    span: float = 24.0,  # span = span (1) - linewidths on each side of resonance covered by the grid - type float scalar
    fixed_drive: float | None = None,  # fixed_drive = u_0 (drive units) - reuse the primary heater drive for a reverse sweep, or fit the peak when None - type float or None
) -> dict:  # return = curve (mixed units) - u0, temps_c (degC), reloma (1), t_ring_k (K), edge and t_ring_reverse_k shape (A,), peak_c, hysteresis_c (degC) and max_branch_gap_k (K) - type dict
    lam = r.lam_line
    # NRZ at the datapath swing around bias_v.
    v_lo, v_hi = r.physics_nrz_levels(bias_v)
    # junction and driver heat of random data at those levels.
    p_j, p_d = r.physics_data_heat(v_lo, v_hi)
    # t_r is the resonance temperature in K on the line at the mean junction bias.
    t_r = r.solver_t_res(lam, 0.5 * (v_lo + v_hi))
    # w is the loaded linewidth in K.
    w = r.physics_linewidth_k(t_r)
    # the grid spans `span` linewidths on each side of resonance.
    tg = np.linspace(t_r - span * w, t_r + span * w, int(n_grid))
    # d ln alpha / dT_heater != 0 - the loss depends on the heater temperature, so physics_state_grid recomputes the optics
    loss_depends_on_heater = r.rp[phase.RING_PARAMETER_COLUMN_LOG_LOSS_HEATER_TEMPERATURE_DERIVATIVE] != 0.0
    # o is the optics on the grid, used while the loss does not depend on the heater temperature.
    o = r.physics_optics(lam, tg, None, v_lo, v_hi)
    # temps are the ambient steps from t_lo_c to t_hi_c, both included, converted to K.
    temps = np.arange(t_lo_c, t_hi_c + 0.5 * step_k, step_k) + T0_K
    bal = {}
    # physics_balance_at_base solves this ring's balance on the grid at one base temperature, cached in bal.
    physics_balance_at_base = functools.partial(_physics_balance_at_base, r, lam, tg, o, loss_depends_on_heater, p_in_w,
                                                v_lo, v_hi, p_j, p_d, bal)
    # physics_fixed_drive_curve follows the quasi-static branch over these ambients at one drive and direction.
    physics_fixed_drive_curve = functools.partial(_physics_fixed_drive_curve, physics_balance_at_base, temps, tg)
    # Only the primary sweep uses the measured peak to infer the unpublished heater drive.
    if fixed_drive is None:
        # the on-line drives 10 degC beyond each end of the sweep bracket the aligned drive.
        u_a, u_b = _physics_drive_on_line(t_hi_c + 10.0, r, t_r, p_j, p_d), _physics_drive_on_line(t_lo_c - 10.0, r, t_r, p_j, p_d)
        # fa and fb are the peak positions in K relative to align_peak_c at the two bracket drives.
        fa, fb = (_physics_peak_ambient(u_a, physics_fixed_drive_curve, temps, direction) - align_peak_c,
                  _physics_peak_ambient(u_b, physics_fixed_drive_curve, temps, direction) - align_peak_c)
        # a root needs opposite signs at the two bracket drives.
        if not fa * fb < 0:
            raise ValueError(f"cannot bracket the loop-open peak at {align_peak_c} degC (peaks {fa + align_peak_c:.1f}, "
                             f"{fb + align_peak_c:.1f})")
        # u0 is the drive whose swept relOMA peaks at align_peak_c.
        u0 = optimize.brentq(_physics_peak_ambient_offset, u_a, u_b,
                             args=(physics_fixed_drive_curve, temps, direction, align_peak_c), xtol=1e-9, rtol=1e-10)
    else:
        # Reversing the ambient sweep changes its history while the applied heater drive stays fixed.
        u0 = fixed_drive
    # y is relOMA, tr the ring temperature and edge the edge flag of the curve at u0 in the chosen direction.
    y, tr, edge = physics_fixed_drive_curve(u0, direction)
    # hysteresis of the fixed-drive line - the opposite sweep at the same drive (where the ring states differ)
    _, tr_rev, _ = physics_fixed_drive_curve(u0, "down" if direction == "up" else "up")
    # gap is the ring-temperature difference in K between the two branches.
    gap = np.abs(tr - tr_rev)
    # A branch difference needs two solved temperatures. An unresolved ambient leaves a NaN gap.
    hyst = gap > 0.05 * w
    # temperatures in degC - the hysteresis window spans the ambients where the branches differ, None when they never do.
    return {"u0": u0, "temps_c": temps - T0_K, "reloma": y, "t_ring_k": tr, "edge": edge,
            "peak_c": _physics_peak_ambient(u0, physics_fixed_drive_curve, temps, direction), "t_ring_reverse_k": tr_rev,
            "hysteresis_c": ([float(temps[hyst].min() - T0_K), float(temps[hyst].max() - T0_K)]
                             if np.any(hyst) else None),
            "max_branch_gap_k": float(np.nanmax(gap)) if np.any(np.isfinite(gap)) else math.nan}
