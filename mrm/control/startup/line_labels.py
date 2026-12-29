# Identify laser lines by how sensor readings change when a heater is swept.
from __future__ import annotations

from collections.abc import Sequence
from numpy.typing import ArrayLike

import numpy as np

from mrm.control.startup.design import (
    NominalDesign,
)


# Drive coordinate w = (code/code_max)^q (array or scalar).
def helper_drive_from_code(
    code: ArrayLike,  # code = heater command (codes) - scalar or array of heater DAC codes - type ArrayLike
    code_max: int,  # code_max = c_max (codes) - heater command at the upper end of the drive coordinate - type int scalar
    q: int,  # q = drive exponent (1) - two for voltage or current drive and one for power drive - type int scalar
) -> np.ndarray | float:  # return = w (1) - drive coordinate in [0, 1], same shape as code - type ndarray or float
    # x = code / code_max is clipped to the converter range [0, 1], and the drive coordinate is w = x^q.
    x = np.clip(np.asarray(code, dtype=np.float64) / float(code_max), 0.0, 1.0)
    return x ** q


# Nearest heater code for drive coordinate w (int64), clipped to [code_min, code_max].
def helper_code_from_drive(
    w: ArrayLike,  # w = drive coordinate (1) - scalar or array of drive values in [0, 1] - type ArrayLike
    code_max: int,  # code_max = c_max (codes) - heater command at the upper end of the drive coordinate - type int scalar
    q: int,  # q = drive exponent (1) - two for voltage or current drive and one for power drive - type int scalar
    code_min: int = 0,  # code_min = c_min (codes) - lower allowed command code - type int scalar
) -> np.ndarray | np.int64:  # return = code (codes) - nearest heater command in [code_min, code_max], same shape as w - type int64 ndarray or scalar
    # invert w = x^q for the code fraction x, then round x * code_max to the nearest allowed code.
    x = np.clip(np.asarray(w, dtype=np.float64), 0.0, 1.0) ** (1.0 / q)
    return np.clip(np.rint(x * code_max), code_min, code_max).astype(np.int64)


# estimate nominal power in W from a code, including heater TCR.
# let x=code/code_max and y=TCR*R_th,heater in 1/W.
# R_th,heater=heater_self_ratio*Z, with Z=FSR_lambda/(s0*P_FSR), the first-order R2 inversion.
# voltage drive solves P*(1+y*P)=x^2*P_drive_fs.
# current drive solves P=x^2*P_drive_fs*(1+y*P).
# floor its denominator at 1e-3.
# power drive uses P=x*P_drive_fs.
# require nominal heater law and full-scale power.
def physics_heater_power_w(
    code: ArrayLike,  # code = heater command (codes) - scalar or array of heater DAC codes - type ArrayLike
    d: NominalDesign,  # d = design (SI units) - nominal heater law, full-scale power, code range and droop y_per_w - type NominalDesign
) -> np.ndarray | float:  # return = P (W) - nominal heater power including TCR droop, same shape as code - type ndarray or float
    # require nominal heater law and full-scale power.
    if d.heater_law is None or d.physics_p_drive_fs_w is None:
        raise ValueError("heater_power_w needs the heater_nominal knowledge token")
    # x = code / code_max, clipped to the converter range [0, 1].
    code_fraction = np.clip(np.asarray(code, dtype=np.float64) / d.code_max, 0.0, 1.0)
    # y is TCR*R_th,heater in 1/W, taken as zero when the design does not supply it.
    y = d.y_per_w or 0.0
    # voltage drive solves P*(1+y*P)=x^2*P_drive_fs.
    if d.heater_law == "voltage":
        # P_cold = x^2 * P_drive_fs is the power at cold resistance.
        cold_power_w = code_fraction ** 2 * d.physics_p_drive_fs_w
        # the positive root of y*P^2 + P - P_cold = 0 is P = (sqrt(1 + 4*y*P_cold) - 1) / (2*y), used only for y > 0.
        return cold_power_w if y <= 0 else (np.sqrt(1.0 + 4.0 * y * cold_power_w) - 1.0) / (2.0 * y)
    # current drive solves P=x^2*P_drive_fs*(1+y*P).
    if d.heater_law == "current":
        # P_cold = x^2 * P_drive_fs is the power at cold resistance.
        cold_power_w = code_fraction ** 2 * d.physics_p_drive_fs_w
        # P = P_cold / (1 - y*P_cold), with the denominator floored at 1e-3.
        return cold_power_w / np.maximum(1.0 - y * cold_power_w, 1e-3)
    # power drive uses P=x*P_drive_fs.
    return code_fraction * d.physics_p_drive_fs_w


# estimate nominal heater supply current in A, using TCR-adjusted resistance.
# current drive returns its set current.
# other laws use sqrt(P/R(T)).
# for power-linear drive this is RMS current, matching electrical.physics_apply_supply_limits.
def physics_heater_current_a(
    code: ArrayLike,  # code = heater command (codes) - scalar or array of heater DAC codes - type ArrayLike
    d: NominalDesign,  # d = design (SI units) - nominal heater law, full scales, cold resistance R0 and droop y_per_w - type NominalDesign
) -> np.ndarray | float:  # return = I (A) - nominal heater supply current, same shape as code - type ndarray or float
    # the TCR-adjusted resistance needs the nominal cold resistance.
    if not d.r_cold_ohm:
        raise ValueError("heater_current_a needs the heater_nominal knowledge token")
    power_w = physics_heater_power_w(code, d)
    resistance_ohm = d.r_cold_ohm * (1.0 + (d.y_per_w or 0.0) * power_w)       # R(T_h) = R0 (1 + TCR R_th,H P) = R0 (1 + y P)
    # x = code / code_max, clipped to the converter range [0, 1].
    code_fraction = np.clip(np.asarray(code, dtype=np.float64) / d.code_max, 0.0, 1.0)
    # current drive returns its set current.
    if d.heater_law == "current" and d.i_fs_a is not None:
        # I = x * I_fs.
        return code_fraction * d.i_fs_a
    # other laws use I = sqrt(P/R(T)), which for power-linear drive is the RMS current.
    return np.sqrt(np.maximum(power_w, 0.0) / resistance_ohm)


# 3. cold start - line labels from the resonance pattern of one sweep
# Positions (in FSR units, from 0) of the first `k` line crossings of a ring heated from the crossing of `first_line`, with their line indices and relative orders.
# Heating lowers the resonance frequency - the resonance meets line m (order offset j) when it has moved by frac((f_first - f_m) / FSR) + j FSRs.
# returns (v (k,), lines (k,), orders (k,)).
def physics_predicted_crossing_pattern(
    line_freq_hz: ArrayLike,  # line_freq_hz = f (Hz) - nominal laser grid frequencies, one entry per line - type ArrayLike
    fsr_hz: float,  # fsr_hz = FSR (Hz) - free spectral range tested for the ring - type float scalar
    first_line: int,  # first_line = starting line (1) - index of the line whose crossing defines position zero - type int scalar
    k: int,  # k = crossings (1) - number of earliest crossings to return - type int scalar
) -> tuple[
    np.ndarray,  # return[0] = v (FSR) - crossing positions from zero in FSR units, length k - type float64 ndarray
    np.ndarray,  # return[1] = lines (1) - line index met at each crossing, length k - type int ndarray
    np.ndarray,  # return[2] = orders (1) - FSR order offset j of each crossing, length k - type int ndarray
]:
    line_frequencies_hz = np.asarray(line_freq_hz, dtype=np.float64)
    n_lines = line_frequencies_hz.size
    # heating lowers the resonance frequency, so it meets line m after frac((f_first - f_m) / FSR) FSRs.
    fractional_crossings = np.mod((line_frequencies_hz[first_line] - line_frequencies_hz) / float(fsr_hz), 1.0)
    # k // n_lines + 2 FSR orders contain more than k crossings.
    repetitions = k // n_lines + 2
    # line m at order offset j is met after frac((f_first - f_m) / FSR) + j FSRs.
    all_crossings = (fractional_crossings[None, :] + np.arange(repetitions)[:, None]).ravel()
    # label each flattened crossing with its line index and its order offset.
    lines = np.tile(np.arange(n_lines), repetitions)
    orders = np.repeat(np.arange(repetitions), n_lines)
    # keep the k earliest crossings, with a stable sort leaving equal positions in line order.
    crossing_order = np.argsort(all_crossings, kind="stable")[:k]
    return (
        all_crossings[crossing_order],
        lines[crossing_order],
        orders[crossing_order],
    )


# g(w) = w^gamma / (1 + c w^gamma) on the grid (gamma, c) - (G*C, K) rows, and the (gamma, c) of each row.
# g maps the drive coordinate w of each resonance to its (scaled) resonance shift - gamma is the drive-law exponent and c the curvature (heater-resistor droop and thermo-optic curvature).
# axes - G = drive-law exponents, C = curvature grid points, K = resonances.
def _assembly_drive_shift_rows(
    w: np.ndarray,  # w = drive coordinate (1) - resonance drive values, shape (K,) - type float64 ndarray
    cs: np.ndarray,  # cs = c (1) - curvature grid, shape (C,) - type float64 ndarray
    gammas: Sequence[float],  # gammas = gamma (1) - drive-law exponents to test, length G - type Sequence[float]
) -> tuple[
    np.ndarray,  # return[0] = g (scaled shift) - transformed drive of each resonance per (gamma, c) row, shape (G*C, K) - type float64 ndarray
    list,  # return[1] = map parameters (1) - (gamma, c) pair of each row, length G*C - type list of tuple
]:
    rows, map_parameters = [], []
    # the rows of each exponent are stacked in turn over the whole curvature grid.
    for exponent in gammas:
        # w^gamma, with a negative drive clipped to zero.
        powered_drive = np.power(np.maximum(w, 0.0), exponent)
        # g(w) = w^gamma / (1 + c w^gamma) for every curvature c.
        rows.append(powered_drive[None, :] / (1.0 + cs[:, None] * powered_drive[None, :]))
        map_parameters += [(float(exponent), float(c)) for c in cs]
    return (
        np.concatenate(rows, axis=0),
        map_parameters,
    )


# label sweep resonances using their spacing pattern and the nominal laser grid.
# sort w_events.
# test FSR, curvature c, exponent gamma, and starting line on grids.
# transform drive by g(w)=w^gamma/(1+c*w^gamma).
# fit g to predicted crossing positions with a linear
# offset and scale.
# at least L+1 crossings expose a full FSR and its distinctive gap.
# curvature range [-0.25, 0.75] covers nominal droop y*P_fs about 0.56 and thermo-optic beta of a few 1e-3/K.
# excluding more strongly bent maps reduces window-A/window-B aliases.
# helper_law_exponents supplies alternative gamma values when the assumed drive law differs from the actual one.
# lines and orders have one entry per sorted crossing.
# orders are relative to the first FSR.
# fsr_hz, curvature, exponent, offset, and scale describe the fit.
# scale is transformed drive per FSR.
# rms is residual in FSR units.
# ambiguity is the best different-label residual divided by the best.
# edge flags an FSR or curvature on the search border.
# such labels can be guesses outside the prior.
# ok requires rms<0.03, ambiguity>amb_min, and more crossings than lines.
# require_interior also rejects edge.
# line-dependent self-heating shifts distort positions by about 0.01 in w.
# in synthetic window-A/B maps with both drive laws, threshold 1.5 confidently mislabelled about 1%.
# threshold two produced none and retained about 80% of correct labels.
# this threshold is a calibration hyperparameter.
def solver_label_lines_by_pattern(
    w_events: ArrayLike,  # w_events = w (1) - drive coordinates of the swept resonance crossings of one ring - type ArrayLike
    line_freq_hz: ArrayLike,  # line_freq_hz = f (Hz) - nominal laser grid frequencies, one entry per line - type ArrayLike
    *,
    fsr_range_hz: tuple = (1.3e12, 2.1e12),  # fsr_range_hz = FSR window (Hz) - low and high ends of the FSR search grid - type tuple of float
    n_fsr: int = 321,  # n_fsr = FSR points (1) - number of FSR grid values - type int
    curvature_range: tuple = (-0.25, 0.75),  # curvature_range = c window (1) - low and high ends of the curvature search grid - type tuple of float
    n_curv: int = 21,  # n_curv = curvature points (1) - number of curvature grid values - type int
    exponents: Sequence[float] = (1.0,),  # exponents = gamma (1) - drive-law exponents to test - type Sequence[float]
    require_interior: bool = True,  # require_interior = interior (1) - reject a fit whose FSR or curvature lies on the search border - type bool
    amb_min: float = 2.0  # amb_min = ambiguity threshold (1) - minimum ratio of the best different-label residual to the best residual - type float
) -> dict:  # return = fit (mixed units) - lines, orders, fsr_hz, curvature, exponent, offset, scale, rms, ambiguity, edge and ok - type dict
    w = np.sort(np.asarray(w_events, dtype=np.float64).ravel())
    f = np.asarray(line_freq_hz, dtype=np.float64)
    n_events, n_lines = w.size, f.size
    out = {
        "lines": np.full(n_events, -1),
        "orders": np.zeros(n_events, int),
        "fsr_hz": np.nan,
        "curvature": np.nan,
        "exponent": np.nan,
        "offset": np.nan,
        "scale": np.nan,
        "rms": np.inf,
        "ambiguity": 0.0,
        "edge": False,
        "ok": False,
    }
    # fewer than three crossings return the unlabelled result.
    if n_events < 3:
        return out
    # test FSR, curvature c, exponent gamma, and starting line on grids.
    fsr_grid = np.linspace(fsr_range_hz[0], fsr_range_hz[1], n_fsr)
    curvature_grid = np.linspace(curvature_range[0], curvature_range[1], n_curv)
    x, map_parameters = _assembly_drive_shift_rows(w, curvature_grid, exponents)  # (G*C, K)
    best = (np.inf, None)
    best_by_labelling = {}
    # each FSR on the grid predicts a different crossing pattern.
    for fsr in fsr_grid:
        # each starting line shifts the predicted pattern cyclically.
        for m in range(n_lines):
            v, line_labels, relative_orders = physics_predicted_crossing_pattern(f, fsr, m, n_events)
            # centre the predicted positions v for a least-squares line.
            vm = v.mean()
            dv = v - vm
            svv = float(dv @ dv)
            # identical predicted positions leave the scale of the fit undetermined.
            if svv <= 0:
                continue
            # fit g = offset + scale*v for every (gamma, c) row, with scale = sum((g - mean g)*dv) / svv.
            xm = x.mean(axis=1, keepdims=True)
            drive_shift_per_fsr = ((x - xm) @ dv) / svv  # (C,)
            offsets = xm[:, 0] - drive_shift_per_fsr * vm
            residuals = x - (offsets[:, None] + drive_shift_per_fsr[:, None] * v[None, :])
            # rms is residual in FSR units, dividing by the scale in transformed drive per FSR.
            rms = np.sqrt(np.mean(residuals**2, axis=1)) / np.where(
                drive_shift_per_fsr > 0, drive_shift_per_fsr, np.nan
            )
            # only a positive scale maps later crossings to larger drive, so other rows are rejected.
            rms = np.where(drive_shift_per_fsr > 0, rms, np.inf)
            j = int(np.nanargmin(rms))
            r = float(rms[j])
            key = tuple(line_labels.tolist())
            # keep the best residual of each distinct label sequence for the ambiguity ratio.
            if r < best_by_labelling.get(key, np.inf):
                best_by_labelling[key] = r
            # keep the overall best FSR, map and starting line.
            if r < best[0]:
                best = (
                    r,
                    (
                        fsr,
                        map_parameters[j],
                        m,
                        line_labels,
                        relative_orders,
                        offsets[j],
                        drive_shift_per_fsr[j],
                    ),
                )
    # no FSR and starting line gave a usable fit, so the labels stay unset.
    if best[1] is None:
        return out
    r0, (fsr, (gm, c), m, line_labels, relative_orders, a, b) = best
    others = [v for kk, v in best_by_labelling.items() if kk != tuple(line_labels.tolist())]
    # ambiguity is the best different-label residual divided by the best, and infinite without a different labelling.
    ambiguity = (min(others) / max(r0, 1e-9)) if others else np.inf
    edge = _validation_on_search_edge(fsr, c, fsr_grid, curvature_grid)
    # ok requires rms<0.03, ambiguity>amb_min, and more crossings than lines.
    out.update(
        lines=line_labels.astype(int),
        orders=relative_orders.astype(int),
        fsr_hz=float(fsr),
        curvature=float(c),
        exponent=float(gm),
        offset=float(a),
        scale=float(b),
        rms=float(r0),
        ambiguity=float(ambiguity),
        edge=edge,
        ok=bool(r0 < 0.03 and ambiguity > amb_min and n_events > n_lines and not (require_interior and edge)),
    )
    return out


# True when the best FSR or curvature sits on the first or last point of its search grid (a grid of one point has no edge).
def _validation_on_search_edge(
    fsr: float,  # fsr = FSR (Hz) - best-fit free spectral range - type float
    c: float,  # c = curvature (1) - best-fit drive-map curvature - type float
    fs: np.ndarray,  # fs = FSR grid (Hz) - uniformly spaced FSR search values, length n_fsr - type float64 ndarray
    cs: np.ndarray,  # cs = curvature grid (1) - uniformly spaced curvature search values, length n_curv - type float64 ndarray
) -> bool:  # return = edge (1) - True when the FSR or curvature lies on the first or last grid point - type bool
    e = False
    # a grid of one point has no edge.
    if fs.size > 1:
        # a value within a quarter grid step of either end lies on that end.
        e |= bool(np.isclose(fsr, fs[0], rtol=0, atol=0.25 * (fs[1] - fs[0]))
                  or np.isclose(fsr, fs[-1], rtol=0, atol=0.25 * (fs[1] - fs[0])))
    # a grid of one point has no edge.
    if cs.size > 1:
        # a value within a quarter grid step of either end lies on that end.
        e |= bool(np.isclose(c, cs[0], rtol=0, atol=0.25 * (cs[1] - cs[0]))
                  or np.isclose(c, cs[-1], rtol=0, atol=0.25 * (cs[1] - cs[0])))
    return e


# Drive-law exponents for the pattern fit (the `exponents` of `solver_label_lines_by_pattern`).
# the heater law is a hypothesis of the uncertainty set (voltage, current, power).
# a power-linear driver
# read in the q = 2 coordinate shows P ~ w^(1/2), and a voltage or current driver read with q = 1 shows P ~ w^2.
# so both are tried - (1, 1/2) for q = 2 and (1, 2) for q = 1.
def helper_law_exponents(
    design: "NominalDesign | None",  # design = design (SI units) - nominal design, currently unused by the exponent choice - type NominalDesign or None
    q: int,  # q = drive exponent (1) - exponent of the drive coordinate in which the sweep was read - type int
) -> tuple:  # return = gamma (1) - drive-law exponents to try in the pattern fit - type tuple of float
    # a power-linear driver read with q = 2 shows P ~ w^(1/2), and a voltage or current driver read with q = 1 shows P ~ w^2.
    return (1.0, 0.5) if int(q) == 2 else (1.0, 2.0)


# the resonances to fit - every map without its lowest resonance when it has at least L + 2 (the first one is often a landing from a state captured at the sweep start, with a different self-heating offset).
def helper_drop_first_resonance(
    events: Sequence,  # events = w (1) - drive coordinates of the resonances of each ring, one array per ring - type Sequence of ArrayLike
    n_lines: int,  # n_lines = L (1) - number of laser lines - type int
) -> list[np.ndarray]:  # return = resonances (1) - sorted drive coordinates to fit, one array per ring with length of its kept resonances - type list[np.ndarray]
    out = []
    # each ring map is sorted and trimmed independently.
    for e in events:
        w = np.sort(np.asarray(e, dtype=np.float64).ravel())
        # drop the lowest resonance only when at least L + 2 remain before dropping.
        out.append(w[1:] if w.size >= n_lines + 2 else w)
    return out


# Extend a fit made without the lowest resonance (`helper_drop_first_resonance`) to every resonance of `w_all` - the dropped one is the crossing just before the first fitted one in the cyclic line order.
def helper_with_first_resonance(
    fit: dict,  # fit = fit (mixed units) - solver_label_lines_by_pattern result for the resonances after the dropped one - type dict
    w_all: ArrayLike,  # w_all = w (1) - drive coordinates of every recorded resonance of the ring - type ArrayLike
    line_freq_hz: ArrayLike,  # line_freq_hz = f (Hz) - nominal laser grid frequencies, one entry per line - type ArrayLike
) -> dict:  # return = fit (mixed units) - copy of fit with the dropped resonance prepended to lines and orders, or fit unchanged - type dict
    w = np.sort(np.asarray(w_all, dtype=np.float64).ravel())
    k = len(fit["lines"])
    # a fit that already covers every resonance, has no labels, or has no FSR is returned unchanged.
    if k == w.size or k == 0 or not np.isfinite(fit.get("fsr_hz", np.nan)):
        return fit
    f = np.asarray(line_freq_hz, dtype=np.float64)
    # the dropped one is the crossing just before the first fitted one in the cyclic line order.
    _, cyc, _ = physics_predicted_crossing_pattern(f, fit["fsr_hz"], int(fit["lines"][0]), f.size)
    out = dict(fit)
    out["lines"] = np.concatenate([[int(cyc[-1])], np.asarray(fit["lines"], int)])
    # the dropped crossing takes order zero, so each fitted order rises by one.
    out["orders"] = np.concatenate([[0], np.asarray(fit["orders"], int) + 1])
    return out


# FSR search window of the pattern fit.
# with the optics_nominal knowledge - the FSR leaf's declared range (it spans every FSR hypothesis of the uncertainty set, lightmatter_2026_eight_ring_transmitter - 1.4-1.9 THz) widened by `margin`, joined with the nominal FSR +- `rel` - else `default` (every FSR hypothesis of lightmatter_2026_eight_ring_transmitter - 1.47-1.88 THz with margin).
# the window must contain every possible device FSR.
# a nominal +/-15% window of 1.53-2.07 THz misses a window-A world at 1.47 THz.
# that restricted fit can confidently assign the wrong pattern.
# tests/verification/test_ctrl_b_calibration.py checks this case.
def helper_fsr_prior_hz(
    design: NominalDesign | None,  # design = design (SI units) - nominal design with optional FSR and declared FSR range - type NominalDesign or None
    rel: float = 0.2,  # rel = half-width (1) - fractional window around the nominal FSR - type float
    default: tuple = (1.3e12, 2.1e12),  # default = window (Hz) - low and high FSR used without optics_nominal knowledge - type tuple of float
    margin: float = 0.03,  # margin = widening (1) - fractional widening of the declared FSR range - type float
) -> tuple:  # return = window (Hz) - low and high ends of the FSR search window - type tuple of float
    # with the optics_nominal knowledge, start from the nominal FSR +- rel.
    if design is not None and design.fsr_hz:
        # the nominal window is FSR * (1 - rel) to FSR * (1 + rel).
        lo, hi = design.fsr_hz * (1.0 - rel), design.fsr_hz * (1.0 + rel)
        rng = getattr(design, "fsr_range_hz", None)
        # the window must contain every possible device FSR, so a declared range is also included.
        if rng is not None:
            # join the declared range widened by margin on each side.
            lo, hi = min(lo, rng[0] * (1.0 - margin)), max(hi, rng[1] * (1.0 + margin))
        # without a declared range the nominal window alone is used.
        return (
            lo,
            hi,
        )
    return default


# jointly fit one bank's shared FSR, drive exponent, and curvature.
# each ring has its own offset, scale, and first line.
# minimize summed per-ring squared residuals for the shared parameters, then choose each ring's best first line and ambiguity there.
# skip rings with fewer than three crossings.
# a border fit fails every ring when require_interior=True.
# return one solver_label_lines_by_pattern result dictionary per ring.
# axes - F = FSR grid points, GC = (gamma, c) rows, L = laser lines.
def solver_label_bank_by_pattern(
    events: Sequence,  # events = w (1) - drive coordinates of the swept resonances of each ring, one array per ring - type Sequence of ArrayLike
    line_freq_hz: ArrayLike,  # line_freq_hz = f (Hz) - nominal laser grid frequencies, one entry per line - type ArrayLike
    *,
    fsr_range_hz: tuple = (1.3e12, 2.1e12),  # fsr_range_hz = FSR window (Hz) - low and high ends of the FSR search grid - type tuple of float
    n_fsr: int = 321,  # n_fsr = FSR points (1) - number of FSR grid values - type int
    curvature_range: tuple = (-0.25, 0.75),  # curvature_range = c window (1) - low and high ends of the curvature search grid - type tuple of float
    n_curv: int = 21,  # n_curv = curvature points (1) - number of curvature grid values - type int
    exponents: Sequence[float] = (1.0,),  # exponents = gamma (1) - drive-law exponents to test - type Sequence[float]
    require_interior: bool = True,  # require_interior = interior (1) - fail every ring when the shared fit lies on the search border - type bool
    amb_min: float = 2.0  # amb_min = ambiguity threshold (1) - minimum ratio of the second-best to the best first-line residual - type float
) -> list[dict]:  # return = fits (mixed units) - one solver_label_lines_by_pattern result dictionary per ring - type list[dict]
    f = np.asarray(line_freq_hz, dtype=np.float64)
    n_l = f.size
    ws = [np.sort(np.asarray(e, dtype=np.float64).ravel()) for e in events]
    fs = np.linspace(fsr_range_hz[0], fsr_range_hz[1], n_fsr)
    cs = np.linspace(curvature_range[0], curvature_range[1], n_curv)
    # skip rings with fewer than three crossings.
    use = [i for i, w in enumerate(ws) if w.size >= 3]
    # one row per (gamma, c) pair of the shared map grid.
    n_gc = len(tuple(exponents)) * n_curv
    tot = np.zeros((n_fsr, n_gc))
    per = {}
    par = None
    # each usable ring adds its residuals on the shared grid.
    for i in use:
        w = ws[i]
        k = w.size
        x, par = _assembly_drive_shift_rows(w, cs, exponents)  # (G*C, K)
        xm = x.mean(axis=1, keepdims=True)
        # r_all has shape (F, GC, L), and a pattern that cannot be fitted keeps an infinite residual.
        r_all = np.full((n_fsr, n_gc, n_l), np.inf)
        # each FSR on the grid predicts a different crossing pattern.
        for a, fsr in enumerate(fs):
            # each first line shifts the predicted pattern cyclically.
            for m in range(n_l):
                v, _, _ = physics_predicted_crossing_pattern(f, fsr, m, k)
                # centre the predicted positions v for a least-squares line.
                dv = v - v.mean()
                svv = float(dv @ dv)
                # identical predicted positions leave the scale of the fit undetermined.
                if svv <= 0:
                    continue
                # fit g = offset + scale*v for every (gamma, c) row, with scale = sum((g - mean g)*dv) / svv.
                drive_shift_per_fsr = ((x - xm) @ dv) / svv
                inter = xm[:, 0] - drive_shift_per_fsr * v.mean()
                resid = x - (inter[:, None] + drive_shift_per_fsr[:, None] * v[None, :])
                # the residual is expressed in FSR units, and a non-positive scale is rejected.
                rms = np.where(
                    drive_shift_per_fsr > 0,
                    np.sqrt(np.mean(resid**2, axis=1))
                    / np.where(drive_shift_per_fsr > 0, drive_shift_per_fsr, 1.0),
                    np.inf,
                )
                r_all[a, :, m] = rms
        # add this ring's squared residual at its best first line, capped at one, to the shared objective.
        tot += np.minimum(r_all.min(axis=2), 1.0) ** 2
        per[i] = r_all
    out = []
    # without a ring of three crossings there is no shared fit, so each ring is fitted alone.
    if not use:
        # an empty ring has no crossings to fit and is not ok.
        return [
            (
                solver_label_lines_by_pattern(
                    w,
                    f,
                    fsr_range_hz=fsr_range_hz,
                    n_fsr=n_fsr,
                    curvature_range=curvature_range,
                    n_curv=n_curv,
                    exponents=exponents,
                    require_interior=require_interior,
                    amb_min=amb_min,
                )
                if w.size
                else {"ok": False, "lines": np.zeros(0, int)}
            )
            for w in ws
        ]
    # the shared FSR, exponent and curvature minimize the summed per-ring squared residuals.
    a, j = np.unravel_index(int(np.argmin(tot)), tot.shape)
    fsr, (gm, c) = fs[a], par[j]
    edge = _validation_on_search_edge(fsr, c, fs, cs)
    # choose each ring's best first line and ambiguity at the shared parameters.
    for i, w in enumerate(ws):
        # a ring skipped for too few crossings reports the shared parameters without labels.
        if i not in per:
            out.append(
                {
                    "lines": np.full(w.size, -1),
                    "orders": np.zeros(w.size, int),
                    "fsr_hz": float(fsr),
                    "curvature": float(c),
                    "exponent": float(gm),
                    "offset": np.nan,
                    "scale": np.nan,
                    "rms": np.inf,
                    "ambiguity": 0.0,
                    "edge": edge,
                    "ok": False,
                }
            )
            # the skipped ring has no first line to choose.
            continue
        r = per[i][a, j]
        o = np.argsort(r)
        m, r0 = int(o[0]), float(r[o[0]])
        v, ln, od = physics_predicted_crossing_pattern(f, fsr, m, w.size)
        # g(w) = w^gamma / (1 + c w^gamma) at the shared exponent and curvature.
        wg = np.power(np.maximum(w, 0.0), gm)
        x = wg / (1.0 + c * wg)
        # least-squares scale of g against the predicted positions v, in transformed drive per FSR.
        dv = v - v.mean()
        b = float(((x - x.mean()) @ dv) / (dv @ dv))
        # ambiguity is the second-best first-line residual divided by the best, and a single line has no alternative.
        amb = float(r[o[1]] / max(r0, 1e-9)) if n_l > 1 else np.inf
        out.append(
            {
                "lines": ln.astype(int),
                "orders": od.astype(int),
                "fsr_hz": float(fsr),
                "curvature": float(c),
                "exponent": float(gm),
                "offset": float(x.mean() - b * v.mean()),
                "scale": b,
                "rms": r0,
                "ambiguity": amb,
                "edge": edge,
                "ok": bool(r0 < 0.03 and amb > amb_min and w.size > n_l and not (require_interior and edge)),
            }
        )
    return out
