# Fit sums of decaying modes and check them against the unreduced heat responses.
from __future__ import annotations

import time
from dataclasses import dataclass
import numpy as np
from mrm.params.extraction import mor

from mrm.params.extraction.heat_study.device import CROSS_R_UM, OBSERVERS, RING_SOURCES, SOURCES, io_log_progress
from mrm.params.extraction.heat_study.observations import helper_pair_list


# Foster fit and verification against the full FEM
F_FIT_HZ = np.logspace(-3, 9.5, 126)    # frequency samples of the fit (from the Krylov ROM), Hz
T_FIT_S = np.logspace(-10, 1, 111)      # step-response samples of the fit, s
# frequencies of the exact full-FEM check, Hz
F_VER_HZ = np.array([0.0, 0.1, 1.0, 10.0, 100.0, 1e3, 3e3, 1e4, 3e4, 1e5, 2e5, 5e5, 1e6, 3e6, 1e7, 1e8])
# non-collocated pairs (every pair except a ring source to ring_mode_weighted or heater_resistor of the same ring) -
# the frequency check counts only where |H| >= 1e-3 |H(0)| (-60 dB)
NONCOLLOCATED_BAND_FLOOR = 1e-3
# residue conditioning bounds, max_k |r_k| / |H(0)| - self pairs are nearly driving-point (little cancellation needed) - non-collocated cross pairs carry a diffusion delay that real poles can only build from mixed-sign residues
CANCEL_SELF, CANCEL_CROSS = 8.0, 25.0


# the common-pole Foster fit of every pair - the arrays of the thermal_rom/1 artefact.
# _solver_fit_from_responses also attaches _roms and _dcs (the Krylov ROMs and the exact DC gains, which `validation_rom_against_fem` uses) and _meta (the flattened pair list).
@dataclass
class FitResult:
    taus: np.ndarray        # (K,) shared time constants, s, slowest first
    self_res: np.ndarray    # (S, O, K) residues of the self pairs, K/W
    cross_res: np.ndarray   # (S, O, D, K) residues of the cross pairs at cross_r, K/W
    dc_self: np.ndarray     # (S, O) exact FEM DC gains, K/W
    dc_cross: np.ndarray    # (S, O, D) exact FEM DC gains, K/W
    cross_r: np.ndarray     # (D,) centre distances, um
    validation: dict
    fit_info: dict


# flatten model pairs into fit data without changing their iteration order.
# return metadata (model, source, observer, distance, row, column), complex frequency responses with shape (n_pairs, len(F_FIT_HZ)), step responses with shape (n_pairs, len(T_FIT_S)), and exact DC gains with shape (n_pairs,).
# all response values are in K/W.
def _packing_responses(
    models: list,
    roms: dict,
    dcs: dict,
):
    meta, Hf, Yt, dc = [], [], [], []
    for ms in models:
        fm = roms[ms.name]
        H = fm.physics_frequency_response(F_FIT_HZ)
        Y = fm.physics_step_response(T_FIT_S)
        for (s, o, d, i, j) in helper_pair_list(ms):
            meta.append((ms.name, s, o, d, i, j))
            Hf.append(H[i, j])
            Yt.append(Y[i, j])
            dc.append(dcs[ms.name][i, j])
    return (
        meta,
        np.array(Hf),
        np.array(Yt),
        np.array(dc),
    )


# Krylov ROM and exact DC gains of each model (the ROM supplies the dense fit data).
# returns (roms, dcs, rom_info), dicts keyed by model name.
def assembly_roms(
    models: list,
    per_decade: float = 3.0,
):
    roms, dcs, rom_info = {}, {}, {}
    for ms in models:
        t0 = time.time()
        roms[ms.name] = ms.fem.assembly_krylov_rom(ms.B, ms.C, per_decade=per_decade)
        dcs[ms.name] = ms.fem.solver_dc_gains(ms.B, ms.C)
        ms.fem.cache_release_dc_factorization()
        rom_dc = roms[ms.name].physics_dc_gain
        rom_info[ms.name] = dict(roms[ms.name].meta, seconds=round(time.time() - t0, 1),
                                 dc_rel_err_max=float(np.max(np.abs(rom_dc - dcs[ms.name]) / np.abs(dcs[ms.name]))))
        io_log_progress(f"ROM {ms.name}: order {roms[ms.name].taus.size}, {rom_info[ms.name]['seconds']} s")
    return (
        roms,
        dcs,
        rom_info,
    )


# fit one shared set of Foster poles to every source-observer pair.
# build a Krylov ROM per model unless roms supplies the (roms, dcs, rom_info) tuple from assembly_roms.
# n_poles starts the fit across tau_min to tau_max in s.
# polish uses self pairs and cross distances polish_d in um.
# min_ratio limits the ratio of adjacent time constants.
# return a FitResult.
def solver_fit_models(
    models: list,
    n_poles: int = 20,
    tau_min: float = 3e-9,
    tau_max: float = 3.0,
    per_decade: float = 3.0,
    polish: bool = True,
    cross_r=CROSS_R_UM,
    polish_d=(20.0, 50.0, 100.0, 300.0, 1000.0),
    min_ratio: float = 1.5,
    roms=None,
) -> FitResult:
    if roms is not None:
        roms, dcs, rom_info = roms
        meta, Hf, Yt, dc = _packing_responses(models, roms, dcs)
        return _solver_fit_from_responses(models, roms, dcs, rom_info, meta, Hf, Yt, dc, n_poles, tau_min, tau_max, polish,
                                   cross_r, polish_d, min_ratio)
    roms, dcs, rom_info = {}, {}, {}
    for ms in models:
        t0 = time.time()
        roms[ms.name] = ms.fem.assembly_krylov_rom(ms.B, ms.C, per_decade=per_decade)
        dcs[ms.name] = ms.fem.solver_dc_gains(ms.B, ms.C)
        ms.fem.cache_release_dc_factorization()
        rom_dc = roms[ms.name].physics_dc_gain
        rom_info[ms.name] = dict(roms[ms.name].meta, seconds=round(time.time() - t0, 1),
                                 dc_rel_err_max=float(np.max(np.abs(rom_dc - dcs[ms.name]) / np.abs(dcs[ms.name]))))
        io_log_progress(f"ROM {ms.name}: order {roms[ms.name].taus.size}, {rom_info[ms.name]['seconds']} s")
    meta, Hf, Yt, dc = _packing_responses(models, roms, dcs)
    return _solver_fit_from_responses(models, roms, dcs, rom_info, meta, Hf, Yt, dc, n_poles, tau_min, tau_max, polish,
                               cross_r, polish_d, min_ratio)


# the common-pole fit of the flattened responses (see `solver_fit_models`), sorted back into a FitResult.
def _solver_fit_from_responses(
    models,
    roms,
    dcs,
    rom_info,
    meta,
    Hf,
    Yt,
    dc,
    n_poles,
    tau_min,
    tau_max,
    polish,
    cross_r,
    polish_d,
    min_ratio,
) -> FitResult:
    polish_rows = [k for k, m in enumerate(meta) if m[3] is None or m[3] in polish_d]
    # driving-point pairs (source weight = observer weight, or nearly - the absorption density and the resonance weight differ only by the ~1 % oxide share) have positive modal residues - fit them non-negative
    driving_point = {(SOURCES.index("heater"), OBSERVERS.index("heater_resistor")),
                     (SOURCES.index("waveguide_absorption"), OBSERVERS.index("ring_mode_weighted"))}
    nonneg = np.array([m[3] is None and (m[1], m[2]) in driving_point for m in meta])
    taus, res, info = mor.solver_fit_common_foster(F_FIT_HZ, Hf, T_FIT_S, Yt, dc, n_poles, tau_min, tau_max,
                                            polish_idx=polish_rows, polish=polish, nonneg=nonneg, min_ratio=min_ratio,
                                            log=io_log_progress)
    info["nonneg_pairs"] = [f"{SOURCES[s]}->{OBSERVERS[o]}" for (s, o) in sorted(driving_point)]
    # residue cancellation - max_k |r_k| / |H(0)|.
    # large values mean large residues of opposite sign that cancel
    cancel = np.abs(res).max(axis=1) / np.abs(dc)
    info["residue_cancellation"] = {
        "definition": "max_k |r_k| / |H(0)| per pair (1 = no cancellation)",
        "max_self": float(max(c for c, m in zip(cancel, meta) if m[3] is None)),
        "max_cross": float(max((c for c, m in zip(cancel, meta) if m[3] is not None), default=0.0)),
        "max_cross_d_le_300um": float(max((c for c, m in zip(cancel, meta) if m[3] is not None and m[3] <= 300),
                                          default=0.0))}
    K = taus.size
    D = len(cross_r)
    self_res = np.zeros((len(SOURCES), len(OBSERVERS), K))
    cross_res = np.zeros((len(SOURCES), len(OBSERVERS), D, K))
    dc_self = np.zeros((len(SOURCES), len(OBSERVERS)))
    dc_cross = np.zeros((len(SOURCES), len(OBSERVERS), D))
    for k, (mname, s, o, d, i, j) in enumerate(meta):
        if d is None:
            self_res[s, o] = res[k]
            dc_self[s, o] = dc[k]
        else:
            di = list(cross_r).index(d)
            cross_res[s, o, di] = res[k]
            dc_cross[s, o, di] = dc[k]
    info.update({"roms": rom_info, "n_pairs": len(meta), "n_polish_pairs": len(polish_rows),
                 "f_fit_hz": [float(F_FIT_HZ[0]), float(F_FIT_HZ[-1]), int(F_FIT_HZ.size)],
                 "t_fit_s": [float(T_FIT_S[0]), float(T_FIT_S[-1]), int(T_FIT_S.size)]})
    fr = FitResult(taus, self_res, cross_res, dc_self, dc_cross, np.asarray(cross_r, float), {}, info)
    fr._roms, fr._dcs, fr._meta = roms, dcs, meta
    return fr


# the fitted Foster model of one pair (d None - the self pair).
def _assembly_pair_model(
    fr: FitResult,
    s: int,
    o: int,
    d,
) -> mor.Foster:
    if d is None:
        return mor.Foster(fr.taus, fr.self_res[s, o])
    return mor.Foster(fr.taus, fr.cross_res[s, o, list(fr.cross_r).index(d)])


# True for a ring source to a ring observer of the same ring.
# these pairs get the full-band frequency check.
def _validation_collocated_pair(
    s: int,
    o: int,
    d,
) -> bool:
    return d is None and SOURCES[s] in RING_SOURCES and OBSERVERS[o] in ("ring_mode_weighted", "heater_resistor")


# compute full-FEM frequency responses and optional TR-BDF2 step responses.
# frequency samples use F_VER_HZ.
# dt0 and t_end are in s.
# each model's record contains Hex with shape (O, S, F), and, when time_check is true, tt in s and Y with shape (O, S, T) in K/W.
# step_error_estimate repeats time stepping with twice the step size.
# one third of the response difference estimates the fine-grid error for this second-order scheme, normalized by the DC gain.
def solver_reference_data(
    models: list,
    n_per_level: int = 40,
    dt0: float = 0.25e-9,
    t_end: float = 2e-2,
    step_error_estimate: bool = True,
    time_check: bool = True,
) -> dict:
    ref = {}
    for ms in models:
        t0 = time.time()
        d = {"Hex": ms.fem.solver_frequency_response(ms.B, ms.C, F_VER_HZ), "freq_seconds": round(time.time() - t0, 1)}
        if time_check:
            t0 = time.time()
            tt, Y = ms.fem.solver_step_response(ms.B, ms.C, dt0=dt0, n_per_level=n_per_level, t_end=t_end)
            err = None
            if step_error_estimate:
                tt2, Y2 = ms.fem.solver_step_response(ms.B, ms.C, dt0=2 * dt0, n_per_level=n_per_level // 2, t_end=t_end)
                Yi = np.array([[np.interp(np.log(tt[1:]), np.log(tt2[1:]), Y2[i, j, 1:])
                                for j in range(Y.shape[1])] for i in range(Y.shape[0])])
                m = (tt[1:] >= 1e-8) & (tt[1:] <= 1e-2)
                dcm = ms.fem.solver_dc_gains(ms.B, ms.C)
                ms.fem.cache_release_dc_factorization()
                err = float(np.max(np.abs(Yi[..., m] - Y[..., 1:][..., m]) / np.abs(dcm[..., None]))) / 3.0
            d.update(tt=tt, Y=Y, disc_err=err, n_steps=int(tt.size - 1), step_seconds=round(time.time() - t0, 1))
            io_log_progress(f"FEM time stepping {ms.name}: {tt.size - 1} steps, {d['step_seconds']} s, discretization error ~ "
                f"{err}")
        ref[ms.name] = d
    return ref


# Errors of the common-pole Foster model against the FULL FEM - exact frequency solves and TR-BDF2 time stepping.
# Frequency - |dB| and |deg| from DC to 1 MHz (collocated self pairs over the whole band. non-collocated pairs only where |H| >= NONCOLLOCATED_BAND_FLOOR |H(0)|).
# Time - max |dy| / y(inf) over 10 ns .. 10 ms.
# the summaries
# (self, nearest neighbour at the pitch, all pairs) pass when they are below the thresholds of the ROM accuracy rule (docs/ARCHITECTURE.md, '5.3 Thermal ROM') - < 2 % of the steady state in time, < 0.3 dB and < 3 deg.
def validation_rom_against_fem(
    fr: FitResult,
    models: list,
    pitch_um: float,
    time_check: bool = True,
    n_per_level: int = 40,
    dt0: float = 0.25e-9,
    t_end: float = 2e-2,
    step_error_estimate: bool = True,
    ref: dict | None = None,
) -> dict:
    out = {"pitch_um": pitch_um, "f_ver_hz": F_VER_HZ.tolist(), "nn_band_floor": NONCOLLOCATED_BAND_FLOOR,
           "time_window_s": [1e-8, 1e-2]}
    fv = F_VER_HZ[F_VER_HZ <= 1e6]
    per_pair = []
    rom_err = {}
    if ref is None:
        ref = solver_reference_data(models, n_per_level, dt0, t_end, step_error_estimate, time_check)
    for ms in models:
        ref_m = ref[ms.name]
        Hex = ref_m["Hex"]
        Hrom = fr._roms[ms.name].physics_frequency_response(F_VER_HZ)
        dc = fr._dcs[ms.name][:, :, None]
        rel = np.abs(Hrom - Hex) / np.abs(dc)
        rom_err[ms.name] = {"max_abs_err_frac_of_dc": float(rel.max()), "seconds": ref_m["freq_seconds"]}
        if time_check:
            tt, Y = ref_m["tt"], ref_m["Y"]
            rom_err[ms.name]["fem_time_steps"] = ref_m["n_steps"]
            rom_err[ms.name]["fem_step_seconds"] = ref_m["step_seconds"]
            rom_err[ms.name]["fem_time_discretization_err_frac_of_dc"] = ref_m["disc_err"]
        for (s, o, d, i, j) in helper_pair_list(ms):
            fm = _assembly_pair_model(fr, s, o, d)
            dc0 = fr._dcs[ms.name][i, j]
            collocated = _validation_collocated_pair(s, o, d)
            mask_f = F_VER_HZ <= 1e6
            db, deg, fmax = mor.validation_freq_errors(fm, F_VER_HZ[mask_f], Hex[i, j, mask_f],
                                            band_floor=None if collocated else NONCOLLOCATED_BAND_FLOOR, dc_ref=dc0)
            rec = {"model": ms.name, "source": SOURCES[s], "observer": OBSERVERS[o], "d_um": d,
                   "dc_k_per_w": float(dc0), "freq_db": float(db), "freq_deg": float(deg),
                   "freq_band_max_hz": float(fmax), "collocated": collocated}
            if time_check:
                rec["time_err"] = float(mor.validation_time_errors(fm, tt, Y[i, j], dc0)[()])
            per_pair.append(rec)
    out["rom_vs_fem"] = rom_err

    # Worst errors (and worst pairs) over the pair records selected by `sel`.
    def helper_summarize_errors(sel):
        rs = [r for r in per_pair if sel(r)]
        d = {"n_pairs": len(rs), "max_db": max(r["freq_db"] for r in rs), "max_deg": max(r["freq_deg"] for r in rs)}
        if time_check:
            d["max_time_err_frac_of_dc"] = max(r["time_err"] for r in rs)
            worst = max(rs, key=lambda r: r["time_err"])
            d["worst_time_pair"] = f"{worst['source']}->{worst['observer']}@{worst['d_um']}"
        worst = max(rs, key=lambda r: r["freq_deg"])
        d["worst_phase_pair"] = f"{worst['source']}->{worst['observer']}@{worst['d_um']}"
        return d

    pitch = min(fr.cross_r, key=lambda x: abs(x - pitch_um))
    out["self"] = helper_summarize_errors(lambda r: r["d_um"] is None)
    out["self_collocated"] = helper_summarize_errors(lambda r: r["collocated"])
    out["nearest_neighbour"] = helper_summarize_errors(lambda r: r["d_um"] == pitch)
    out["nearest_neighbour"]["d_um"] = float(pitch)
    out["all_pairs"] = helper_summarize_errors(lambda r: True)
    out["key_pairs"] = [r for r in per_pair if (r["d_um"] is None or r["d_um"] == pitch)
                        and r["source"] in ("heater", "waveguide_absorption", "aggressor")]
    thr_time, thr_db, thr_deg = 0.02, 0.3, 3.0
    out["thresholds"] = {"time_err_frac_of_dc": thr_time, "db": thr_db, "deg": thr_deg}
    ok = lambda d: (d["max_db"] < thr_db and d["max_deg"] < thr_deg  # noqa: E731
                    and (not time_check or d["max_time_err_frac_of_dc"] < thr_time))
    out["pass_self"] = bool(ok(out["self"]))
    out["pass_nearest_neighbour"] = bool(ok(out["nearest_neighbour"]))
    out["pass_all_pairs"] = bool(ok(out["all_pairs"]))
    # flat keys that mrm.plant.thermal.io_load_rom reads - the worst of the self and nearest-neighbour terms.
    # superposition_rel_err is filled in by the 3-D stage (the 8-ring bank).
    self_and_nn = [out["self"], out["nearest_neighbour"]]
    out["step_max_rel_err"] = max(d.get("max_time_err_frac_of_dc", np.nan) for d in self_and_nn)
    out["freq_max_db_err"] = max(d["max_db"] for d in self_and_nn)
    out["freq_max_deg_err"] = max(d["max_deg"] for d in self_and_nn)
    out["superposition_rel_err"] = None
    out["_per_pair"] = per_pair
    return out
