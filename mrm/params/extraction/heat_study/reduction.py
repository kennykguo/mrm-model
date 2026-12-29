# Fit sums of decaying modes and check them against the unreduced heat responses.
from __future__ import annotations

from collections.abc import Callable
from functools import partial
from operator import itemgetter
import time
from dataclasses import dataclass
import numpy as np
from mrm.params.extraction import mor

from mrm.params.extraction.heat_study.device import (
    CROSS_R_UM, OBSERVERS, RING_SOURCES, SOURCES, helper_distance_from_pitch, io_log_progress,
)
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
# axes - P = flattened source-observer pairs, F = fit frequencies F_FIT_HZ, T = fit times T_FIT_S.
# axes - O = observer rows of a model's C, S = source columns of its B.
def _packing_responses(
    models: list,  # models = models (mixed units) - ring and site ModelSet objects - type list of ModelSet
    roms: dict,  # roms = ROMs (K/W) - Krylov Foster models keyed by model name - type dict of mor.Foster
    dcs: dict,  # dcs = DC gains (K/W) - exact FEM DC gains keyed by model name, each value shape (O, S) - type dict of float ndarrays
) -> tuple[
    list,  # return[0] = meta (mixed units) - (model, source, observer, distance um or None, row, column) per pair - type list of tuples, length P
    np.ndarray,  # return[1] = Hf (K/W) - ROM frequency responses - type complex ndarray, shape (P, F)
    np.ndarray,  # return[2] = Yt (K/W) - ROM unit-step responses - type float ndarray, shape (P, T)
    np.ndarray,  # return[3] = dc (K/W) - exact FEM DC gains - type float ndarray, shape (P,)
]:
    meta, Hf, Yt, dc = [], [], [], []
    # sample each model's ROM once on the fit grids.
    for ms in models:
        fm = roms[ms.name]
        H = fm.physics_frequency_response(F_FIT_HZ)
        Y = fm.physics_step_response(T_FIT_S)
        # append every valid pair of this model in helper_pair_list order.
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
# axes - O = observer rows of a model's C, S = source columns of its B.
def assembly_roms(
    models: list,  # models = models (mixed units) - ring and site ModelSet objects - type list of ModelSet
    per_decade: float = 3.0,  # per_decade = shifts (1/decade) - Krylov shifts per frequency decade - type float scalar
) -> tuple[
    dict,  # return[0] = roms (K/W) - Krylov Foster models keyed by model name - type dict of mor.Foster
    dict,  # return[1] = dcs (K/W) - exact FEM DC gains keyed by model name, each value shape (O, S) - type dict of float ndarrays
    dict,  # return[2] = rom_info (mixed units) - ROM metadata, build seconds and largest relative DC error by model name - type dict
]:
    roms, dcs, rom_info = {}, {}, {}
    # build the ROM and the exact DC gains of each model, then free the DC factorization.
    for ms in models:
        t0 = time.time()
        roms[ms.name] = ms.fem.assembly_krylov_rom(ms.B, ms.C, per_decade=per_decade)
        dcs[ms.name] = ms.fem.solver_dc_gains(ms.B, ms.C)
        ms.fem.cache_release_dc_factorization()
        rom_dc = roms[ms.name].physics_dc_gain
        # record the build time and the largest relative DC error of the ROM against the exact gains.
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
    models: list,  # models = models (mixed units) - ring and site ModelSet objects - type list of ModelSet
    n_poles: int = 20,  # n_poles = K0 (1) - number of poles that starts the fit - type int scalar
    tau_min: float = 3e-9,  # tau_min = tau_min (s) - shortest initial time constant - type float scalar
    tau_max: float = 3.0,  # tau_max = tau_max (s) - longest initial time constant - type float scalar
    per_decade: float = 3.0,  # per_decade = shifts (1/decade) - Krylov shifts per frequency decade - type float scalar
    polish: bool = True,  # polish = polish (1) - run the variable-projection polish of the poles - type bool
    cross_r: tuple = CROSS_R_UM,  # cross_r = d (um) - centre distances of the cross-term table - type tuple of floats
    polish_d: tuple = (20.0, 50.0, 100.0, 300.0, 1000.0),  # polish_d = d_polish (um) - cross distances included in the polish - type tuple of floats
    min_ratio: float = 1.5,  # min_ratio = ratio (1) - smallest allowed ratio of adjacent time constants - type float scalar
    roms: tuple | None = None,  # roms = ROMs (mixed units) - (roms, dcs, rom_info) from assembly_roms, or None to build them here - type tuple | None
) -> (
    FitResult  # return = fit (mixed units) - common-pole Foster fit with residues and DC gains in K/W - type FitResult
):
    # reuse ROMs that the caller already built, for example across the fit ladder.
    if roms is not None:
        roms, dcs, rom_info = roms
        meta, Hf, Yt, dc = _packing_responses(models, roms, dcs)
        # fit the flattened responses of the supplied ROMs.
        return _solver_fit_from_responses(models, roms, dcs, rom_info, meta, Hf, Yt, dc, n_poles, tau_min, tau_max, polish,
                                   cross_r, polish_d, min_ratio)
    roms, dcs, rom_info = {}, {}, {}
    # build the ROM and the exact DC gains of each model, then free the DC factorization.
    for ms in models:
        t0 = time.time()
        roms[ms.name] = ms.fem.assembly_krylov_rom(ms.B, ms.C, per_decade=per_decade)
        dcs[ms.name] = ms.fem.solver_dc_gains(ms.B, ms.C)
        ms.fem.cache_release_dc_factorization()
        rom_dc = roms[ms.name].physics_dc_gain
        # record the build time and the largest relative DC error of the ROM against the exact gains.
        rom_info[ms.name] = dict(roms[ms.name].meta, seconds=round(time.time() - t0, 1),
                                 dc_rel_err_max=float(np.max(np.abs(rom_dc - dcs[ms.name]) / np.abs(dcs[ms.name]))))
        io_log_progress(f"ROM {ms.name}: order {roms[ms.name].taus.size}, {rom_info[ms.name]['seconds']} s")
    meta, Hf, Yt, dc = _packing_responses(models, roms, dcs)
    return _solver_fit_from_responses(models, roms, dcs, rom_info, meta, Hf, Yt, dc, n_poles, tau_min, tau_max, polish,
                               cross_r, polish_d, min_ratio)


# the common-pole fit of the flattened responses (see `solver_fit_models`), sorted back into a FitResult.
# axes - P = flattened source-observer pairs, F = fit frequencies F_FIT_HZ, T = fit times T_FIT_S.
# axes - O = observer rows of a model's C, S = source columns of its B.
def _solver_fit_from_responses(
    models: list,  # models = models (mixed units) - ring and site ModelSet objects - type list of ModelSet
    roms: dict,  # roms = ROMs (K/W) - Krylov Foster models keyed by model name - type dict of mor.Foster
    dcs: dict,  # dcs = DC gains (K/W) - exact FEM DC gains keyed by model name, each value shape (O, S) - type dict of float ndarrays
    rom_info: dict,  # rom_info = ROM records (mixed units) - ROM metadata keyed by model name - type dict
    meta: list,  # meta = pairs (mixed units) - (model, source, observer, distance um or None, row, column) per pair - type list of tuples, length P
    Hf: np.ndarray,  # Hf = H (K/W) - ROM frequency responses - type complex ndarray, shape (P, F)
    Yt: np.ndarray,  # Yt = y (K/W) - ROM unit-step responses - type float ndarray, shape (P, T)
    dc: np.ndarray,  # dc = H(0) (K/W) - exact FEM DC gains imposed on the fit - type float ndarray, shape (P,)
    n_poles: int,  # n_poles = K0 (1) - number of poles that starts the fit - type int scalar
    tau_min: float,  # tau_min = tau_min (s) - shortest initial time constant - type float scalar
    tau_max: float,  # tau_max = tau_max (s) - longest initial time constant - type float scalar
    polish: bool,  # polish = polish (1) - run the variable-projection polish of the poles - type bool
    cross_r: tuple,  # cross_r = d (um) - centre distances of the cross-term table - type tuple of floats
    polish_d: tuple,  # polish_d = d_polish (um) - cross distances included in the polish - type tuple of floats
    min_ratio: float,  # min_ratio = ratio (1) - smallest allowed ratio of adjacent time constants - type float scalar
) -> (
    FitResult  # return = fit (mixed units) - common-pole Foster fit with residues and DC gains in K/W - type FitResult
):
    # the polish uses every self pair and the cross pairs at the polish_d distances.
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
    # K is the number of fitted poles and D the number of cross distances in the artefact arrays.
    K = taus.size
    D = len(cross_r)
    self_res = np.zeros((len(SOURCES), len(OBSERVERS), K))
    cross_res = np.zeros((len(SOURCES), len(OBSERVERS), D, K))
    dc_self = np.zeros((len(SOURCES), len(OBSERVERS)))
    dc_cross = np.zeros((len(SOURCES), len(OBSERVERS), D))
    # scatter each flattened pair back into its self or cross slot.
    for k, (mname, s, o, d, i, j) in enumerate(meta):
        # a pair without a distance is a self pair.
        if d is None:
            self_res[s, o] = res[k]
            dc_self[s, o] = dc[k]
        else:
            # a cross pair goes to the column of its distance in cross_r.
            di = list(cross_r).index(d)
            cross_res[s, o, di] = res[k]
            dc_cross[s, o, di] = dc[k]
    # record the ROMs, the pair counts and the fit grids with the fit.
    info.update({"roms": rom_info, "n_pairs": len(meta), "n_polish_pairs": len(polish_rows),
                 "f_fit_hz": [float(F_FIT_HZ[0]), float(F_FIT_HZ[-1]), int(F_FIT_HZ.size)],
                 "t_fit_s": [float(T_FIT_S[0]), float(T_FIT_S[-1]), int(T_FIT_S.size)]})
    fr = FitResult(taus, self_res, cross_res, dc_self, dc_cross, np.asarray(cross_r, float), {}, info)
    fr._roms, fr._dcs, fr._meta = roms, dcs, meta
    return fr


# the fitted Foster model of one pair (d None - the self pair).
def _assembly_pair_model(
    fr: FitResult,  # fr = fit (mixed units) - common-pole Foster fit with residues in K/W - type FitResult
    s: int,  # s = source (1) - source index into SOURCES - type int scalar
    o: int,  # o = observer (1) - observer index into OBSERVERS - type int scalar
    d: float | None,  # d = d (um) - cross centre distance from cross_r, or None for the self pair - type float | None
) -> (
    mor.Foster  # return = model (K/W) - Foster model of this pair with the shared time constants - type mor.Foster
):
    # a pair without a distance uses the self residues.
    if d is None:
        return mor.Foster(fr.taus, fr.self_res[s, o])
    return mor.Foster(fr.taus, fr.cross_res[s, o, list(fr.cross_r).index(d)])


# True for a ring source to a ring observer of the same ring.
# these pairs get the full-band frequency check.
def _validation_collocated_pair(
    s: int,  # s = source (1) - source index into SOURCES - type int scalar
    o: int,  # o = observer (1) - observer index into OBSERVERS - type int scalar
    d: float | None,  # d = d (um) - cross centre distance, or None for a self pair - type float | None
) -> (
    bool  # return = collocated (1) - True for a ring source to ring_mode_weighted or heater_resistor of the same ring - type bool
):
    return d is None and SOURCES[s] in RING_SOURCES and OBSERVERS[o] in ("ring_mode_weighted", "heater_resistor")


# compute full-FEM frequency responses and optional TR-BDF2 step responses.
# frequency samples use F_VER_HZ.
# dt0 and t_end are in s.
# each model's record contains Hex with shape (O, S, F), and, when time_check is true, tt in s and Y with shape (O, S, T) in K/W.
# step_error_estimate repeats time stepping with twice the step size.
# one third of the response difference estimates the fine-grid error for this second-order scheme, normalized by the DC gain.
def solver_reference_data(
    models: list,  # models = models (mixed units) - ring and site ModelSet objects - type list of ModelSet
    n_per_level: int = 40,  # n_per_level = steps (1) - time steps per step-size level - type int scalar
    dt0: float = 0.25e-9,  # dt0 = dt0 (s) - first time step - type float scalar
    t_end: float = 2e-2,  # t_end = t_end (s) - time at which stepping stops - type float scalar
    step_error_estimate: bool = True,  # step_error_estimate = estimate (1) - repeat time stepping at twice the step for an error estimate - type bool
    time_check: bool = True,  # time_check = check (1) - run time stepping in addition to the frequency solves - type bool
) -> (
    dict  # return = reference (mixed units) - per-model records with Hex, and tt, Y and disc_err when time_check is true - type dict
):
    ref = {}
    # compute the exact reference responses of each model.
    for ms in models:
        t0 = time.time()
        # solve the exact frequency responses and record their solve time.
        d = {"Hex": ms.fem.solver_frequency_response(ms.B, ms.C, F_VER_HZ), "freq_seconds": round(time.time() - t0, 1)}
        # add the TR-BDF2 step responses when the time check runs.
        if time_check:
            t0 = time.time()
            tt, Y = ms.fem.solver_step_response(ms.B, ms.C, dt0=dt0, n_per_level=n_per_level, t_end=t_end)
            err = None
            # repeat time stepping with twice the step size to estimate the discretization error.
            if step_error_estimate:
                # twice the first step with half the steps per level keeps each level's duration.
                tt2, Y2 = ms.fem.solver_step_response(ms.B, ms.C, dt0=2 * dt0, n_per_level=n_per_level // 2, t_end=t_end)
                # interpolate the coarse run onto the fine time grid in log time.
                Yi = np.array([[np.interp(np.log(tt[1:]), np.log(tt2[1:]), Y2[i, j, 1:])
                                for j in range(Y.shape[1])] for i in range(Y.shape[0])])
                # compare only within 10 ns to 10 ms, the window of the time check.
                m = (tt[1:] >= 1e-8) & (tt[1:] <= 1e-2)
                dcm = ms.fem.solver_dc_gains(ms.B, ms.C)
                ms.fem.cache_release_dc_factorization()
                # one third of the difference estimates the fine-grid error of this second-order scheme, normalized by the DC gain.
                err = float(np.max(np.abs(Yi[..., m] - Y[..., 1:][..., m]) / np.abs(dcm[..., None]))) / 3.0
            # record the step responses, the error estimate, the step count and the stepping time.
            d.update(tt=tt, Y=Y, disc_err=err, n_steps=int(tt.size - 1), step_seconds=round(time.time() - t0, 1))
            io_log_progress(f"FEM time stepping {ms.name}: {tt.size - 1} steps, {d['step_seconds']} s, discretization error ~ "
                f"{err}")
        ref[ms.name] = d
    return ref


# Worst errors (and worst pairs) over the pair records selected by `sel`.
def _helper_summarize_errors(
    per_pair: list,  # per_pair = records (mixed units) - per-pair error records built by validation_rom_against_fem - type list of dicts
    time_check: bool,  # time_check = check (1) - the records carry step-response errors - type bool
    sel: Callable[[dict], bool],  # sel = selector (1) - predicate that keeps a per-pair record - type Callable[[dict], bool]
) -> (
    dict  # return = summary (mixed units) - pair count, worst dB, deg and time errors and the worst pairs - type dict
):
    rs = [r for r in per_pair if sel(r)]
    d = {"n_pairs": len(rs), "max_db": max(r["freq_db"] for r in rs), "max_deg": max(r["freq_deg"] for r in rs)}
    # the worst time error exists only when the time check ran.
    if time_check:
        d["max_time_err_frac_of_dc"] = max(r["time_err"] for r in rs)
        worst = max(rs, key=itemgetter("time_err"))
        d["worst_time_pair"] = f"{worst['source']}->{worst['observer']}@{worst['d_um']}"
    # name the pair with the largest phase error.
    worst = max(rs, key=itemgetter("freq_deg"))
    d["worst_phase_pair"] = f"{worst['source']}->{worst['observer']}@{worst['d_um']}"
    # return the summary of the selected pairs.
    return d


# keep the self pairs, the records without a cross distance.
def _helper_select_self_pair(
    record: dict,  # record = pair record (mixed units) - one per-pair error record - type dict
) -> (
    bool  # return = keep (1) - True when the record has no cross distance - type bool
):
    # self pairs store d_um as None.
    return record["d_um"] is None


# keep the collocated pairs.
def _helper_select_collocated_pair(
    record: dict,  # record = pair record (mixed units) - one per-pair error record - type dict
) -> (
    bool  # return = keep (1) - the collocated flag of the record - type bool
):
    # the record already carries its collocated flag.
    return record["collocated"]


# keep the pairs at one cross distance.
def _helper_select_pair_at_distance(
    d_um: float,  # d_um = d (um) - cross distance to keep - type float scalar
    record: dict,  # record = pair record (mixed units) - one per-pair error record - type dict
) -> (
    bool  # return = keep (1) - True when the record lies at d_um - type bool
):
    # compare the stored cross distance with the requested one.
    return record["d_um"] == d_um


# keep every pair.
def _helper_select_every_pair(
    record: dict,  # record = pair record (mixed units) - one per-pair error record, ignored - type dict
) -> (
    bool  # return = keep (1) - always True - type bool
):
    # the all-pairs summary keeps each record.
    return True


# check one error summary against the ROM accuracy thresholds, with the time error only when the time check ran.
def _validation_summary_within_thresholds(
    d: dict,  # d = summary (mixed units) - output of _helper_summarize_errors - type dict
    thr_time: float,  # thr_time = time threshold (1) - largest step error as a fraction of the steady state - type float scalar
    thr_db: float,  # thr_db = dB threshold (dB) - largest frequency-response magnitude error - type float scalar
    thr_deg: float,  # thr_deg = phase threshold (deg) - largest frequency-response phase error - type float scalar
    time_check: bool,  # time_check = check (1) - the summary carries a step-response error - type bool
) -> (
    bool  # return = pass (1) - True when every checked error is below its threshold - type bool
):
    # the dB and phase errors always count, and the time error counts only when the time check ran.
    return (d["max_db"] < thr_db and d["max_deg"] < thr_deg
            and (not time_check or d["max_time_err_frac_of_dc"] < thr_time))


# Errors of the common-pole Foster model against the FULL FEM - exact frequency solves and TR-BDF2 time stepping.
# Frequency - |dB| and |deg| from DC to 1 MHz (collocated self pairs over the whole band. non-collocated pairs only where |H| >= NONCOLLOCATED_BAND_FLOOR |H(0)|).
# Time - max |dy| / y(inf) over 10 ns .. 10 ms.
# the summaries
# (self, nearest neighbour at the pitch, all pairs) pass when they are below the thresholds of the ROM accuracy rule (docs/reference/ARCHITECTURE.md, '5.3 Heat response') - < 2 % of the steady state in time, < 0.3 dB and < 3 deg.
def validation_rom_against_fem(
    fr: FitResult,  # fr = fit (mixed units) - common-pole Foster fit carrying its ROMs and exact DC gains - type FitResult
    models: list,  # models = models (mixed units) - ring and site ModelSet objects - type list of ModelSet
    pitch_um: float,  # pitch_um = pitch (um) - ring pitch that selects the nearest-neighbour distance - type float scalar
    time_check: bool = True,  # time_check = check (1) - include step-response errors - type bool
    n_per_level: int = 40,  # n_per_level = steps (1) - time steps per step-size level of the reference - type int scalar
    dt0: float = 0.25e-9,  # dt0 = dt0 (s) - first time step of the reference - type float scalar
    t_end: float = 2e-2,  # t_end = t_end (s) - time at which reference stepping stops - type float scalar
    step_error_estimate: bool = True,  # step_error_estimate = estimate (1) - estimate the reference discretization error - type bool
    ref: dict | None = None,  # ref = reference (mixed units) - output of solver_reference_data, or None to compute it here - type dict | None
) -> (
    dict  # return = report (mixed units) - per-pair errors, summaries, thresholds and pass flags - type dict
):
    out = {"pitch_um": pitch_um, "f_ver_hz": F_VER_HZ.tolist(), "nn_band_floor": NONCOLLOCATED_BAND_FLOOR,
           "time_window_s": [1e-8, 1e-2]}
    fv = F_VER_HZ[F_VER_HZ <= 1e6]
    per_pair = []
    rom_err = {}
    # compute the full-FEM reference unless the caller supplies it.
    if ref is None:
        ref = solver_reference_data(models, n_per_level, dt0, t_end, step_error_estimate, time_check)
    # compare each model's ROM and each fitted pair with the full FEM.
    for ms in models:
        ref_m = ref[ms.name]
        Hex = ref_m["Hex"]
        Hrom = fr._roms[ms.name].physics_frequency_response(F_VER_HZ)
        dc = fr._dcs[ms.name][:, :, None]
        # ROM frequency error as a fraction of each pair's exact DC gain.
        rel = np.abs(Hrom - Hex) / np.abs(dc)
        rom_err[ms.name] = {"max_abs_err_frac_of_dc": float(rel.max()), "seconds": ref_m["freq_seconds"]}
        # record the time-stepping cost and its discretization error estimate.
        if time_check:
            tt, Y = ref_m["tt"], ref_m["Y"]
            rom_err[ms.name]["fem_time_steps"] = ref_m["n_steps"]
            rom_err[ms.name]["fem_step_seconds"] = ref_m["step_seconds"]
            rom_err[ms.name]["fem_time_discretization_err_frac_of_dc"] = ref_m["disc_err"]
        # evaluate the fitted Foster model of every pair against the exact responses up to 1 MHz.
        for (s, o, d, i, j) in helper_pair_list(ms):
            fm = _assembly_pair_model(fr, s, o, d)
            dc0 = fr._dcs[ms.name][i, j]
            collocated = _validation_collocated_pair(s, o, d)
            mask_f = F_VER_HZ <= 1e6
            # collocated self pairs count over the whole band, non-collocated pairs only above the band floor.
            db, deg, fmax = mor.validation_freq_errors(fm, F_VER_HZ[mask_f], Hex[i, j, mask_f],
                                            band_floor=None if collocated else NONCOLLOCATED_BAND_FLOOR, dc_ref=dc0)
            rec = {"model": ms.name, "source": SOURCES[s], "observer": OBSERVERS[o], "d_um": d,
                   "dc_k_per_w": float(dc0), "freq_db": float(db), "freq_deg": float(deg),
                   "freq_band_max_hz": float(fmax), "collocated": collocated}
            # add the step-response error when the time check runs.
            if time_check:
                rec["time_err"] = float(mor.validation_time_errors(fm, tt, Y[i, j], dc0)[()])
            per_pair.append(rec)
    out["rom_vs_fem"] = rom_err

    # the tabulated cross distance closest to the ring pitch is the nearest neighbour.
    pitch = min(fr.cross_r, key=partial(helper_distance_from_pitch, pitch_um))
    out["self"] = _helper_summarize_errors(per_pair, time_check, _helper_select_self_pair)
    out["self_collocated"] = _helper_summarize_errors(per_pair, time_check, _helper_select_collocated_pair)
    out["nearest_neighbour"] = _helper_summarize_errors(per_pair, time_check, partial(_helper_select_pair_at_distance, pitch))
    out["nearest_neighbour"]["d_um"] = float(pitch)
    out["all_pairs"] = _helper_summarize_errors(per_pair, time_check, _helper_select_every_pair)
    # keep the self and nearest-neighbour records of the heater, absorption and aggressor sources.
    out["key_pairs"] = [r for r in per_pair if (r["d_um"] is None or r["d_um"] == pitch)
                        and r["source"] in ("heater", "waveguide_absorption", "aggressor")]
    # thresholds of the ROM accuracy rule - 2 % of the steady state in time, 0.3 dB and 3 deg.
    thr_time, thr_db, thr_deg = 0.02, 0.3, 3.0
    out["thresholds"] = {"time_err_frac_of_dc": thr_time, "db": thr_db, "deg": thr_deg}
    out["pass_self"] = bool(_validation_summary_within_thresholds(out["self"], thr_time, thr_db, thr_deg, time_check))
    out["pass_nearest_neighbour"] = bool(_validation_summary_within_thresholds(out["nearest_neighbour"], thr_time, thr_db,
                                                                               thr_deg, time_check))
    out["pass_all_pairs"] = bool(_validation_summary_within_thresholds(out["all_pairs"], thr_time, thr_db, thr_deg,
                                                                       time_check))
    # flat keys that mrm.plant.thermal.io_load_rom reads - the worst of the self and nearest-neighbour terms.
    # superposition_rel_err is filled in by the 3-D stage (the 8-ring bank).
    self_and_nn = [out["self"], out["nearest_neighbour"]]
    out["step_max_rel_err"] = max(d.get("max_time_err_frac_of_dc", np.nan) for d in self_and_nn)
    out["freq_max_db_err"] = max(d["max_db"] for d in self_and_nn)
    out["freq_max_deg_err"] = max(d["max_deg"] for d in self_and_nn)
    out["superposition_rel_err"] = None
    # keep every per-pair record with the report.
    out["_per_pair"] = per_pair
    return out
