# Identify laser lines by how sensor readings change when a heater is swept.
from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from mrm.control.startup.design import (
    NominalDesign,
)


# Drive coordinate w = (code/code_max)^q (array or scalar).
def helper_drive_from_code(
    code,
    code_max: int,  # code_max = c_max (codes) - heater command at the upper end of the drive coordinate - type int scalar
    q: int,
):
    x = np.clip(np.asarray(code, dtype=np.float64) / float(code_max), 0.0, 1.0)
    return x ** q


# Nearest heater code for drive coordinate w (int64), clipped to [code_min, code_max].
def helper_code_from_drive(
    w,
    code_max: int,  # code_max = c_max (codes) - heater command at the upper end of the drive coordinate - type int scalar
    q: int,
    code_min: int = 0,  # code_min = c_min (codes) - lower allowed command code - type int scalar
):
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
    code,
    d: NominalDesign,
):
    if d.heater_law is None or d.physics_p_drive_fs_w is None:
        raise ValueError("heater_power_w needs the heater_nominal knowledge token")
    code_fraction = np.clip(np.asarray(code, dtype=np.float64) / d.code_max, 0.0, 1.0)
    y = d.y_per_w or 0.0
    if d.heater_law == "voltage":
        cold_power_w = code_fraction ** 2 * d.physics_p_drive_fs_w
        return cold_power_w if y <= 0 else (np.sqrt(1.0 + 4.0 * y * cold_power_w) - 1.0) / (2.0 * y)
    if d.heater_law == "current":
        cold_power_w = code_fraction ** 2 * d.physics_p_drive_fs_w
        return cold_power_w / np.maximum(1.0 - y * cold_power_w, 1e-3)
    return code_fraction * d.physics_p_drive_fs_w


# estimate nominal heater supply current in A, using TCR-adjusted resistance.
# current drive returns its set current.
# other laws use sqrt(P/R(T)).
# for power-linear drive this is RMS current, matching electrical.physics_apply_supply_limits.
def physics_heater_current_a(
    code,
    d: NominalDesign,
):
    if not d.r_cold_ohm:
        raise ValueError("heater_current_a needs the heater_nominal knowledge token")
    power_w = physics_heater_power_w(code, d)
    resistance_ohm = d.r_cold_ohm * (1.0 + (d.y_per_w or 0.0) * power_w)       # R(T_h) = R0 (1 + TCR R_th,H P) = R0 (1 + y P)
    code_fraction = np.clip(np.asarray(code, dtype=np.float64) / d.code_max, 0.0, 1.0)
    if d.heater_law == "current" and d.i_fs_a is not None:
        return code_fraction * d.i_fs_a
    return np.sqrt(np.maximum(power_w, 0.0) / resistance_ohm)


# 3. cold start - line labels from the resonance pattern of one sweep
# Positions (in FSR units, from 0) of the first `k` line crossings of a ring heated from the crossing of `first_line`, with their line indices and relative orders.
# Heating lowers the resonance frequency - the resonance meets line m (order offset j) when it has moved by frac((f_first - f_m) / FSR) + j FSRs.
# returns (v (k,), lines (k,), orders (k,)).
def physics_predicted_crossing_pattern(
    line_freq_hz,
    fsr_hz: float,
    first_line: int,
    k: int,
):
    line_frequencies_hz = np.asarray(line_freq_hz, dtype=np.float64)
    n_lines = line_frequencies_hz.size
    fractional_crossings = np.mod((line_frequencies_hz[first_line] - line_frequencies_hz) / float(fsr_hz), 1.0)
    repetitions = k // n_lines + 2
    all_crossings = (fractional_crossings[None, :] + np.arange(repetitions)[:, None]).ravel()
    lines = np.tile(np.arange(n_lines), repetitions)
    orders = np.repeat(np.arange(repetitions), n_lines)
    crossing_order = np.argsort(all_crossings, kind="stable")[:k]
    return (
        all_crossings[crossing_order],
        lines[crossing_order],
        orders[crossing_order],
    )


# g(w) = w^gamma / (1 + c w^gamma) on the grid (gamma, c) - (G*C, K) rows, and the (gamma, c) of each row.
# g maps the drive coordinate w of each resonance to its (scaled) resonance shift - gamma is the drive-law exponent and c the curvature (heater-resistor droop and thermo-optic curvature).
def _assembly_drive_shift_rows(
    w,
    cs,
    gammas,
):
    rows, map_parameters = [], []
    for exponent in gammas:
        powered_drive = np.power(np.maximum(w, 0.0), exponent)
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
    w_events,
    line_freq_hz,
    *,
    fsr_range_hz=(1.3e12, 2.1e12),
    n_fsr: int = 321,
    curvature_range=(-0.25, 0.75),
    n_curv: int = 21,
    exponents=(1.0,),
    require_interior: bool = True,
    amb_min: float = 2.0
) -> dict:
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
    if n_events < 3:
        return out
    fsr_grid = np.linspace(fsr_range_hz[0], fsr_range_hz[1], n_fsr)
    curvature_grid = np.linspace(curvature_range[0], curvature_range[1], n_curv)
    x, map_parameters = _assembly_drive_shift_rows(w, curvature_grid, exponents)  # (G*C, K)
    best = (np.inf, None)
    best_by_labelling = {}
    for fsr in fsr_grid:
        for m in range(n_lines):
            v, line_labels, relative_orders = physics_predicted_crossing_pattern(f, fsr, m, n_events)
            vm = v.mean()
            dv = v - vm
            svv = float(dv @ dv)
            if svv <= 0:
                continue
            xm = x.mean(axis=1, keepdims=True)
            drive_shift_per_fsr = ((x - xm) @ dv) / svv  # (C,)
            offsets = xm[:, 0] - drive_shift_per_fsr * vm
            residuals = x - (offsets[:, None] + drive_shift_per_fsr[:, None] * v[None, :])
            rms = np.sqrt(np.mean(residuals**2, axis=1)) / np.where(
                drive_shift_per_fsr > 0, drive_shift_per_fsr, np.nan
            )
            rms = np.where(drive_shift_per_fsr > 0, rms, np.inf)
            j = int(np.nanargmin(rms))
            r = float(rms[j])
            key = tuple(line_labels.tolist())
            if r < best_by_labelling.get(key, np.inf):
                best_by_labelling[key] = r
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
    if best[1] is None:
        return out
    r0, (fsr, (gm, c), m, line_labels, relative_orders, a, b) = best
    others = [v for kk, v in best_by_labelling.items() if kk != tuple(line_labels.tolist())]
    ambiguity = (min(others) / max(r0, 1e-9)) if others else np.inf
    edge = _validation_on_search_edge(fsr, c, fsr_grid, curvature_grid)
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
    fsr,
    c,
    fs,
    cs,
) -> bool:
    e = False
    if fs.size > 1:
        e |= bool(np.isclose(fsr, fs[0], rtol=0, atol=0.25 * (fs[1] - fs[0]))
                  or np.isclose(fsr, fs[-1], rtol=0, atol=0.25 * (fs[1] - fs[0])))
    if cs.size > 1:
        e |= bool(np.isclose(c, cs[0], rtol=0, atol=0.25 * (cs[1] - cs[0]))
                  or np.isclose(c, cs[-1], rtol=0, atol=0.25 * (cs[1] - cs[0])))
    return e


# Drive-law exponents for the pattern fit (the `exponents` of `solver_label_lines_by_pattern`).
# the heater law is a hypothesis of the uncertainty set (voltage, current, power).
# a power-linear driver
# read in the q = 2 coordinate shows P ~ w^(1/2), and a voltage or current driver read with q = 1 shows P ~ w^2.
# so both are tried - (1, 1/2) for q = 2 and (1, 2) for q = 1.
def helper_law_exponents(
    design: "NominalDesign | None",
    q: int,
) -> tuple:
    return (1.0, 0.5) if int(q) == 2 else (1.0, 2.0)


# the resonances to fit - every map without its lowest resonance when it has at least L + 2 (the first one is often a landing from a state captured at the sweep start, with a different self-heating offset).
def helper_drop_first_resonance(
    events: Sequence,
    n_lines: int,
) -> list[np.ndarray]:
    out = []
    for e in events:
        w = np.sort(np.asarray(e, dtype=np.float64).ravel())
        out.append(w[1:] if w.size >= n_lines + 2 else w)
    return out


# Extend a fit made without the lowest resonance (`helper_drop_first_resonance`) to every resonance of `w_all` - the dropped one is the crossing just before the first fitted one in the cyclic line order.
def helper_with_first_resonance(
    fit: dict,
    w_all,
    line_freq_hz,
) -> dict:
    w = np.sort(np.asarray(w_all, dtype=np.float64).ravel())
    k = len(fit["lines"])
    if k == w.size or k == 0 or not np.isfinite(fit.get("fsr_hz", np.nan)):
        return fit
    f = np.asarray(line_freq_hz, dtype=np.float64)
    _, cyc, _ = physics_predicted_crossing_pattern(f, fit["fsr_hz"], int(fit["lines"][0]), f.size)
    out = dict(fit)
    out["lines"] = np.concatenate([[int(cyc[-1])], np.asarray(fit["lines"], int)])
    out["orders"] = np.concatenate([[0], np.asarray(fit["orders"], int) + 1])
    return out


# FSR search window of the pattern fit.
# with the optics_nominal knowledge - the FSR leaf's declared range (it spans every FSR hypothesis of the uncertainty set, g26 - 1.4-1.9 THz) widened by `margin`, joined with the nominal FSR +- `rel` - else `default` (every FSR hypothesis of g26 - 1.47-1.88 THz with margin).
# the window must contain every possible device FSR.
# a nominal +/-15% window of 1.53-2.07 THz misses a window-A world at 1.47 THz.
# that restricted fit can confidently assign the wrong pattern.
# tests/verification/test_ctrl_b_calibration.py checks this case.
def helper_fsr_prior_hz(
    design: NominalDesign | None,
    rel: float = 0.2,
    default=(1.3e12, 2.1e12),
    margin: float = 0.03,
) -> tuple:
    if design is not None and design.fsr_hz:
        lo, hi = design.fsr_hz * (1.0 - rel), design.fsr_hz * (1.0 + rel)
        rng = getattr(design, "fsr_range_hz", None)
        if rng is not None:
            lo, hi = min(lo, rng[0] * (1.0 - margin)), max(hi, rng[1] * (1.0 + margin))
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
def solver_label_bank_by_pattern(
    events: Sequence,
    line_freq_hz,
    *,
    fsr_range_hz=(1.3e12, 2.1e12),
    n_fsr: int = 321,
    curvature_range=(-0.25, 0.75),
    n_curv: int = 21,
    exponents=(1.0,),
    require_interior: bool = True,
    amb_min: float = 2.0
) -> list[dict]:
    f = np.asarray(line_freq_hz, dtype=np.float64)
    n_l = f.size
    ws = [np.sort(np.asarray(e, dtype=np.float64).ravel()) for e in events]
    fs = np.linspace(fsr_range_hz[0], fsr_range_hz[1], n_fsr)
    cs = np.linspace(curvature_range[0], curvature_range[1], n_curv)
    use = [i for i, w in enumerate(ws) if w.size >= 3]
    n_gc = len(tuple(exponents)) * n_curv
    tot = np.zeros((n_fsr, n_gc))
    per = {}
    par = None
    for i in use:
        w = ws[i]
        k = w.size
        x, par = _assembly_drive_shift_rows(w, cs, exponents)  # (G*C, K)
        xm = x.mean(axis=1, keepdims=True)
        r_all = np.full((n_fsr, n_gc, n_l), np.inf)
        for a, fsr in enumerate(fs):
            for m in range(n_l):
                v, _, _ = physics_predicted_crossing_pattern(f, fsr, m, k)
                dv = v - v.mean()
                svv = float(dv @ dv)
                if svv <= 0:
                    continue
                drive_shift_per_fsr = ((x - xm) @ dv) / svv
                inter = xm[:, 0] - drive_shift_per_fsr * v.mean()
                resid = x - (inter[:, None] + drive_shift_per_fsr[:, None] * v[None, :])
                rms = np.where(
                    drive_shift_per_fsr > 0,
                    np.sqrt(np.mean(resid**2, axis=1))
                    / np.where(drive_shift_per_fsr > 0, drive_shift_per_fsr, 1.0),
                    np.inf,
                )
                r_all[a, :, m] = rms
        tot += np.minimum(r_all.min(axis=2), 1.0) ** 2
        per[i] = r_all
    out = []
    if not use:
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
    a, j = np.unravel_index(int(np.argmin(tot)), tot.shape)
    fsr, (gm, c) = fs[a], par[j]
    edge = _validation_on_search_edge(fsr, c, fs, cs)
    for i, w in enumerate(ws):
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
            continue
        r = per[i][a, j]
        o = np.argsort(r)
        m, r0 = int(o[0]), float(r[o[0]])
        v, ln, od = physics_predicted_crossing_pattern(f, fsr, m, w.size)
        wg = np.power(np.maximum(w, 0.0), gm)
        x = wg / (1.0 + c * wg)
        dv = v - v.mean()
        b = float(((x - x.mean()) @ dv) / (dv @ dv))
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
