# tabulate waveform corrections to the static average of two NRZ levels.
# the control plant averages the static powers at levels 0 and 1.
# a real field has finite photon lifetime, and junction transitions pass through intermediate detunings.
# this LUT compares those time-domain and static results in the same normalized model.
# apply its ratios or differences to exact static plant values.
# the LUT interface exists, but the control kernel does not yet apply it.
# with time in bit periods, UI, the normalized field obeys
# db/dt = -(1 + j x(t)) b / (2 tau_p) - j / (2 tau_p).
# x = 2 Delta/kappa is detuning in half-widths and tau_p = 1/kappa in UI.
# the static field is -j/(1 + j x), with energy u = |b|^2 = 1/(1 + x^2).
# physical stored energy is 4 kappa_e P_in u / kappa^2.
# drop and loss power are their decay rates times that energy.
# through power divided by P_in is 1 + 4 r_e Im(b) + 4 r_e^2 u, where r_e = kappa_e/kappa.
# `physics_normalized_node` follows a cyclic pattern with a single-pole junction-charge
# edge.
# its 10-90 percent rise is t_r, so tau_edge = t_r/ln(9).
# this edge shape
# is an approximation to the full driver and nonlinear junction.
# OMA is the largest difference of conditional level means over sampling phase in [0, 2 UI), refined between samples.
# eye height is not tabulated.
# x_c = (x0 + x1)/2, w = |x1 - x0|/2 is swing in full linewidths, and p is the density of the higher-x level.
# symmetry stores only x_c >= 0 and swaps
# p with 1 - p on reflection.
# further axes are transition density, t_r/UI, tau_p/UI, and r_e.
# only through-port OMA needs the r_e axis.
# interpolate time-domain and analytic static quantities at the same corners, then form their ratio.
# this cancels much of the interpolation error.
# mean energy corrects drop, loss, and heat together.
# mean through power follows energy conservation because stored energy has zero net change over a period.
# `io_load_lut` verifies stored data and build hashes.
# `WaveformLUT.helper_lookup_corrections` raises outside its domain by default.
# the compiled lookup returns status bits and clamped values.
# non-finite inputs give NaNs.
# transition density must also obey
# td <= 2 min(p, 1 - p).
# backscatter, loss modulation, other resonance orders, noncanonical edges, and PAM4 are outside this model.
# see docs/how-to/RERUN-A-SOLVER-STUDY.md.
# `assembly_waveform_lut` and the module CLI generate float32 tables plus a JSON sidecar.
# the sidecar records the validity domain and numerical checks.
# the 3 percent mean-drop check holds only for small swings, about 0.25 FWHM or less.
from __future__ import annotations

import json

import numpy as np
from numpy.typing import ArrayLike

from mrm.waveform.patterns import helper_markov_bits, helper_pattern_densities
from mrm.waveform.lut_artifact import EXTRACTED_DIR, SCHEMA, WaveformLUT, _io_config_hash, io_load_lut
from mrm.waveform.lut_interpolation import (
    F6_OMA_D_TD,
    F6_U_TD,
    F7_OMA_T_TD,
    N_F6,
    N_F7,
    N_OUT,
    OUT_C_MEAN,
    OUT_C_OMA_DROP,
    OUT_C_OMA_THRU,
    OUT_D_MEAN_U,
    OUT_D_OMA_DROP,
    OUT_D_OMA_THRU,
    ST_NONFINITE,
    ST_P1,
    ST_RE,
    ST_TAU,
    ST_TD,
    ST_TR,
    ST_W,
    ST_XC,
    _TAB6_AXES,
    LutDomainError,
    helper_interpolate_lut_corrections,
    helper_interpolate_lut_corrections_strict,
    physics_lut_query_keys,
)
from mrm.waveform.normalized import _assembly_lut_group_nodes, physics_normalized_mean_correction, physics_normalized_node, helper_samples_per_bit

__all__ = [
    "SCHEMA", "EXTRACTED_DIR", "DEFAULT_AXES", "F6_U_TD", "F6_OMA_D_TD", "N_F6", "F7_OMA_T_TD", "N_F7",
    "OUT_C_MEAN", "OUT_C_OMA_THRU", "OUT_D_OMA_THRU", "OUT_C_OMA_DROP", "OUT_D_OMA_DROP", "OUT_D_MEAN_U", "N_OUT",
    "ST_XC", "ST_W", "ST_P1", "ST_TD", "ST_TR", "ST_TAU", "ST_RE", "ST_NONFINITE",
    "helper_samples_per_bit", "physics_normalized_node", "physics_normalized_mean_correction", "helper_interpolate_lut_corrections", "helper_interpolate_lut_corrections_strict",
    "physics_lut_query_keys", "WaveformLUT", "assembly_waveform_lut", "io_load_lut", "LutDomainError", "validation_prbs_mean_correction",
    "validation_lut_interpolation_accuracy",
]

# default node axes (design choices - ranges in docs/how-to/RERUN-A-SOLVER-STUDY.md).
# tau_p/UI 0.07-0.25 covers Q_L 2020-4200 at 50-56 Gb/s and 1310 nm (tau_p = Q/w0 = 1.4-2.9 ps - the lightmatter_2025/lightmatter_2026_eight_ring_transmitter presets run 56 and 50 Gb/s), but at 25 Gb/s only Q_L >= 4030.
# t_r/UI goes up to 0.7.
# the swings go up to 1 FWHM (the relOMA acceptance numbers need about 0.5-0.7).
# the mark density is 0.3-0.7 with a transition density up to 0.6 (= 2 x 0.3, so every node is a feasible Markov pattern - PRBS has td = 2^(k-1)/(2^k - 1), slightly above 0.5).
DEFAULT_AXES = {
    "xc": [0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0, 2.25, 2.5, 2.75, 3.0, 3.5, 4.0, 5.0, 6.0],
    "w": [0.0, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0],
    "p1": [0.3, 0.5, 0.7],
    "td": [0.0, 0.15, 0.3, 0.45, 0.6],
    "tr": [0.0, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.7],
    "tau": [0.07, 0.085, 0.1, 0.125, 0.15, 0.175, 0.2, 0.25],
    "re": [0.3, 0.4, 0.5, 0.6, 0.7],
}


# builder
# build the table on `axes` (default DEFAULT_AXES).
# one cyclic Markov pattern of n_bits per (p1, td) (seed seed + 1000 i_p1 + 100 i_td), the same pattern for every (xc, w, tr, tau) node, so the table is smooth across them.
# the nodes run in parallel (numba prange).
# the td = 0
# and w = 0 nodes are exact without simulation (no transitions — the static levels. no swing — u = L(x_c), OMA 0).
# U_TD is stored as c_node x U_ST(nominal p1), so the analytic static part of the lookup carries the node's own correction exactly.
def assembly_waveform_lut(
    axes: dict | None = None,  # axes = nodes (1) - node lists for xc, w, p1, td, tr, tau and re, or None for DEFAULT_AXES - type dict or None
    *,
    n_bits: int = 1024,  # n_bits = n (1) - length of each Markov pattern - type int scalar
    n_warm: int = 32,  # n_warm = n_warm (1) - bits run before recording - type int scalar
    base_samples: int = 32,  # base_samples = s_min (1) - smallest number of samples per unit interval - type int scalar
    seed: int = 2026,  # seed = seed (1) - base random seed of the patterns - type int scalar
    progress: bool = False,  # progress = flag (1) - print a line after each (p1, td) group - type bool scalar
) -> WaveformLUT:  # return = table (mixed units) - float32 tables with configuration, hash and build evidence - type WaveformLUT
    import time

    # build the table on `axes` (default DEFAULT_AXES).
    ax = {k: np.asarray(v, dtype=float) for k, v in (DEFAULT_AXES if axes is None else axes).items()}
    nxc, nw, np1, ntd, ntr, ntau, nre = (ax[k].size for k in _TAB6_AXES + ("re",))
    s_tau = np.array([helper_samples_per_bit(t, base_samples) for t in ax["tau"]], np.int64)
    t6 = np.zeros((nxc, nw, np1, ntd, ntr, ntau, N_F6))          # tab6 before flattening (field axis last)
    t7 = np.zeros((nxc, nw, np1, ntd, ntr, ntau, N_F7, nre))     # tab7 before flattening (field, re axes last)
    xc = ax["xc"][:, None]
    w = ax["w"][None, :]
    lor0 = 1.0 / (1.0 + (xc - w) ** 2)                 # (nxc, nw) - static L(x) of level 0 (x = xc - w)
    lor1 = 1.0 / (1.0 + (xc + w) ** 2)                 # and of level 1 (x = xc + w)
    lor_gap = np.abs(lor1 - lor0)                      # static drop OMA (u units)
    re_factor = 4.0 * ax["re"] * (1.0 - ax["re"])      # 4 r_e (1 - r_e) - through OMA per drop OMA (static)
    patterns = {}
    t_start = time.time()
    # one cyclic Markov pattern per (p1, td), the same pattern for every (xc, w, tr, tau) node.
    for ip, p1 in enumerate(ax["p1"]):
        u_st_nominal = p1 * lor1 + (1 - p1) * lor0         # (nxc, nw) - static mean u at the node's nominal p1
        # each transition density gets its own pattern.
        for it, td in enumerate(ax["td"]):
            # the td = 0 nodes are exact without simulation - no transitions leave the static levels.
            if td <= 0.0:
                t6[:, :, ip, it, :, :, F6_U_TD] = u_st_nominal[:, :, None, None]
                t6[:, :, ip, it, :, :, F6_OMA_D_TD] = lor_gap[:, :, None, None]
                t7[:, :, ip, it, :, :, F7_OMA_T_TD, :] = lor_gap[:, :, None, None, None] * re_factor  # static through OMA
                # no pattern is simulated for this node.
                continue
            # seed + 1000 i_p1 + 100 i_td selects the pattern of this (p1, td) group.
            bits = helper_markov_bits(n_bits, p1, td, seed=seed + 1000 * ip + 100 * it)
            patterns[f"{p1:g}_{td:g}"] = list(helper_pattern_densities(bits))
            o6 = np.zeros((nxc, nw, ntr, ntau, 4))
            o7 = np.zeros((nxc, nw, ntr, ntau, 2, nre))
            _assembly_lut_group_nodes(ax["xc"], ax["w"], ax["tr"], ax["tau"], s_tau, ax["re"], bits, int(n_warm), o6, o7)
            # U_TD is stored as c_node x U_ST(nominal p1).
            t6[:, :, ip, it, :, :, F6_U_TD] = o6[..., 0] / o6[..., 1] * u_st_nominal[:, :, None, None]
            t6[:, :, ip, it, :, :, F6_OMA_D_TD] = o6[..., 2]
            t7[:, :, ip, it, :, :, F7_OMA_T_TD, :] = o7[..., 0, :]
            # report the elapsed build time after each group.
            if progress:
                print(f"waveform LUT: p1={p1:g} td={td:g} done ({time.time() - t_start:.1f} s)", flush=True)  # seconds since the build started
    # tables are flattened in C order for the compiled lookup, with the field axis first.
    tab6 = np.moveaxis(t6, -1, 0).reshape(N_F6, -1)
    tab7 = np.moveaxis(t7, -2, 0).reshape(N_F7, -1)
    config = {"schema": SCHEMA, "axes": {k: v.tolist() for k, v in ax.items()}, "n_bits": int(n_bits),
              "n_warm": int(n_warm), "base_samples": int(base_samples), "samples_per_bit": s_tau.tolist(),
              "seed": int(seed), "pattern": "cyclic two-state Markov (driver.markov_bits, best of 64 seeds)",
              "edge": "single pole, tau_e = t_r/ln 9", "integrator": "exponential, Simpson exponent + first-order "
              "forcing correction (tcmt_time._mode_step)", "model": "normalized single-mode TCMT, g = 0, q = 0",
              "oma": "max over phases [0, 2 UI) of |P1 - P0|, parabola-refined", "storage": "float32"}
    lut = WaveformLUT(ax, tab6.astype(np.float32), tab7.astype(np.float32), config, _io_config_hash(config),
                      validation={"build_seconds": round(time.time() - t_start, 1), "pattern_stats": patterns})
    return lut


# validation
# the test quantity of the LUT requirement — |c_mean - 1|, the correction to the mean drop power, for PRBS data.
# for PRBS-`order` data at tau_p/UI = tau_ui (3 ps at a 20 ps UI is 0.15), computed directly (without the table) over a grid of detuning x_c, swing w and edge rise time t_r/UI.
# returns the maximum and where it occurs, the largest swing below which the correction stays under `limit` for every x_c and t_r, the maxima per swing and the full grid ("c_mean").
def validation_prbs_mean_correction(
    tau_ui: float = 0.15,  # tau_ui = tau_p/UI (1) - photon lifetime in unit intervals - type float scalar
    *,
    order: int = 9,  # order = k (1) - PRBS order of the test pattern - type int scalar
    xc: ArrayLike | None = None,  # xc = x_c (1) - midpoint detunings, or None for DEFAULT_AXES["xc"] - type ArrayLike of length n_xc or None
    w: ArrayLike | None = None,  # w = w (1) - half swings, or None for the built-in swing list - type ArrayLike of length n_w or None
    tr: ArrayLike | None = None,  # tr = t_r/UI (1) - rise times, or None for DEFAULT_AXES["tr"] - type ArrayLike of length n_tr or None
    limit: float = 0.03,  # limit = limit (1) - largest acceptable |c_mean - 1| - type float scalar
) -> dict:  # return = check (1) - maximum correction, its location, largest passing swing, per-swing maxima and the grid - type dict
    from mrm.waveform.patterns import helper_prbs_bits
    xc = np.asarray(DEFAULT_AXES["xc"] if xc is None else xc, float)  # caller grid or the default x_c axis
    w = np.asarray([0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0] if w is None else w, float)  # caller grid or the built-in swings
    tr = np.asarray(DEFAULT_AXES["tr"] if tr is None else tr, float)  # caller grid or the default rise-time axis
    bits = helper_prbs_bits(order)
    c = np.zeros((xc.size, w.size, tr.size))
    # computed directly (without the table) over a grid of detuning x_c, swing w and edge rise time t_r/UI.
    for i, xc_i in enumerate(xc):
        # each swing places the levels at x_c - w and x_c + w.
        for j, w_j in enumerate(w):
            # each edge rise time of the grid.
            for k, tr_k in enumerate(tr):
                c[i, j, k] = physics_normalized_mean_correction(xc_i - w_j, xc_i + w_j, bits, tau_ui, tr_k, re_grid=(0.5,))  # levels x_c -+ w
    # |c_mean - 1| is the correction to the mean drop power.
    dev = np.abs(c - 1.0)
    imax = np.unravel_index(int(np.argmax(dev)), dev.shape)
    # a swing passes when it and every smaller swing stay under `limit` for every x_c and t_r.
    ok_w = [float(w_j) for j, w_j in enumerate(w) if np.all(dev[:, : j + 1, :] < limit)]
    # no passing swing is reported as 0, and the t_r breakdown needs w = 0.3 in the grid.
    return {"tau_ui": float(tau_ui), "pattern": f"PRBS{order}", "max_abs_correction": float(dev.max()),
            "at": {"xc": float(xc[imax[0]]), "w": float(w[imax[1]]), "tr_ui": float(tr[imax[2]])},
            "max_swing_w_below_limit": max(ok_w) if ok_w else 0.0, "limit": float(limit),
            "max_abs_correction_by_w": {f"{w_j:g}": float(dev[:, j, :].max()) for j, w_j in enumerate(w)},
            "max_abs_correction_by_tr_at_w0p3": ({f"{tr_k:g}": float(dev[:, list(w).index(0.3), k].max())
                                                  for k, tr_k in enumerate(tr)} if 0.3 in list(w) else {}),
            "grid": {"xc": xc.tolist(), "w": w.tolist(), "tr": tr.tolist()}, "c_mean": c.tolist()}


# off-node accuracy — random queries inside the domain against direct normalized runs.
# the direct runs use fresh Markov patterns with the queried p1 and td, so the pattern sampling is included.
# the errors — |dc_mean| (absolute).
# the through-OMA difference |d(oma_td - oma_st)| relative to the largest static through OMA at that swing (4 r_e (1 - r_e) max_x |L(x + w) - L(x - w)|).
# and the OMA ratio error where the static OMA exceeds 25 % of that maximum.
# practical=True restricts the queries to x_c 0.3-3, w 0.05-0.6, p1 = td = 0.5, t_r <= 0.5, tau 0.1-0.2 and r_e 0.4-0.6.
def validation_lut_interpolation_accuracy(
    lut: WaveformLUT,  # lut = table (mixed units) - lookup table under test - type WaveformLUT
    n_random: int = 200,  # n_random = n (1) - number of random queries - type int scalar
    seed: int = 7,  # seed = seed (1) - random generator seed of the queries - type int scalar
    n_bits: int = 1024,  # n_bits = n_bits (1) - length of each fresh Markov pattern - type int scalar
    practical: bool = False,  # practical = flag (1) - restrict queries to the practical operating range - type bool scalar
) -> dict:  # return = errors (1) - maxima and 95th percentiles of the three error measures and the query counts - type dict
    rng = np.random.default_rng(seed)
    axes = lut.axes
    err_c_mean, err_oma_diff, err_oma_ratio = [], [], []
    x_scan = np.linspace(0.0, 6.0, 1201)
    # off-node accuracy — random queries inside the domain against direct normalized runs.
    for _ in range(int(n_random)):
        # practical=True restricts the queries to x_c 0.3-3, w 0.05-0.6, p1 = td = 0.5, t_r <= 0.5, tau 0.1-0.2 and r_e 0.4-0.6.
        if practical:
            xc, w, p1, td = rng.uniform(0.3, 3.0), rng.uniform(0.05, 0.6), 0.5, 0.5
            tr, tau, re_ = rng.uniform(0, 0.5), rng.uniform(0.1, 0.2), rng.uniform(0.4, 0.6)
        else:
            # other queries fill the domain, with td kept below 2 min(p1, 1 - p1).
            xc = rng.uniform(0, axes["xc"][-1])
            w = rng.uniform(0.02, axes["w"][-1])
            p1 = float(rng.choice([0.5, rng.uniform(axes["p1"][0], axes["p1"][-1])]))
            td = rng.uniform(0.05, min(axes["td"][-1], 2 * min(p1, 1 - p1)))
            tr = rng.uniform(axes["tr"][0], axes["tr"][-1])
            tau = rng.uniform(axes["tau"][0], axes["tau"][-1])
            re_ = rng.uniform(axes["re"][0], axes["re"][-1])  # uniform over the r_e axis
        # the direct runs use fresh Markov patterns with the queried p1 and td, so the pattern sampling is included.
        bits = helper_markov_bits(n_bits, p1, td, seed=int(rng.integers(1 << 30)))
        direct = physics_normalized_node(xc - w, xc + w, bits, tau, tr, re_grid=(re_,))
        interpolated = lut.helper_lookup_corrections(xc - w, xc + w, p1, td, tr, tau, re_)
        err_c_mean.append(abs(interpolated["c_mean"] - direct["c_mean"]))
        # 4 r_e (1 - r_e) max_x |L(x + w) - L(x - w)| is the largest static through OMA at this swing.
        scale = 4 * re_ * (1 - re_) * np.max(np.abs(1 / (1 + (x_scan + w) ** 2) - 1 / (1 + (x_scan - w) ** 2)))
        err_oma_diff.append(abs(interpolated["d_oma_thru"] - (direct["oma_thru_td"][0] - direct["oma_thru_st"][0])) / scale)
        # the OMA ratio error where the static OMA exceeds 25 % of that maximum.
        if direct["oma_thru_st"][0] > 0.25 * scale:
            err_oma_ratio.append(abs(interpolated["c_oma_thru"] - direct["oma_thru_td"][0] / direct["oma_thru_st"][0]))  # |dc_oma_thru| (absolute)
    err_c_mean, err_oma_diff, err_oma_ratio = np.array(err_c_mean), np.array(err_oma_diff), np.array(err_oma_ratio)
    # an empty ratio list reports None for its maximum.
    return {"n": int(n_random), "practical": bool(practical),
            "c_mean_abs_err_max": float(err_c_mean.max()), "c_mean_abs_err_p95": _helper_percentile_or_none(err_c_mean, 95),
            "oma_thru_diff_err_rel_scale_max": float(err_oma_diff.max()),
            "oma_thru_diff_err_rel_scale_p95": _helper_percentile_or_none(err_oma_diff, 95),
            "c_oma_thru_abs_err_max": float(err_oma_ratio.max()) if err_oma_ratio.size else None,
            "c_oma_thru_abs_err_p95": _helper_percentile_or_none(err_oma_ratio, 95),
            "n_ratio": int(err_oma_ratio.size)}


# percentile p of the errors x, or None for an empty error list.
def _helper_percentile_or_none(
    x: np.ndarray,  # x = errors (1) - error values of one measure - type float array of length n_err
    p: float,  # p = p (percent) - percentile to report - type float scalar
) -> float | None:  # return = percentile (1) - the p-th percentile of x, or None when x is empty - type float scalar or None
    # an empty error list has no percentile.
    return float(np.percentile(x, p)) if x.size else None


# `python -m mrm.waveform.lut [--name nrz] [--quick]` — build, validate and save the artefact.
def io_run_lut_command(
    argv: list[str] | None = None,  # argv = arguments (1) - command-line arguments, or None to read sys.argv - type list of str or None
) -> int:  # return = code (1) - process exit status, 0 after a saved artefact - type int scalar
    import argparse
    import time
    # options choose the artefact name, quick smoke-test axes and the number of validation queries.
    parser = argparse.ArgumentParser(description="build the waveform data-modulation LUT artefact (mrm/waveform/lut.py)")
    parser.add_argument("--name", default=None, help="artefact name (default nrz; quick with --quick)")
    parser.add_argument("--quick", action="store_true", help="small axes (smoke test), not for the engine")
    parser.add_argument("--n-random", type=int, default=300)
    args = parser.parse_args(argv)
    name = args.name or ("quick" if args.quick else "nrz")  # default nrz, or quick with --quick
    # a quick table must not replace the engine artefact.
    if args.quick and name == "nrz":
        parser.error("--quick builds a smoke-test table: it must not replace the engine artefact waveform_lut_nrz")
    axes = None
    # small axes (smoke test), not for the engine.
    if args.quick:
        axes = {"xc": [0, 1, 2, 6], "w": [0, 0.3, 1.0], "p1": [0.3, 0.5, 0.7], "td": [0, 0.3, 0.6],
                "tr": [0, 0.7], "tau": [0.07, 0.25], "re": [0.3, 0.7]}
    # build the table and report the elapsed time.
    t0 = time.time()
    lut = assembly_waveform_lut(axes, progress=True)
    print(f"built in {time.time() - t0:.1f} s", flush=True)
    t1 = time.time()
    # the tables as stored (float32) are what the engine sees - validate those
    lut = WaveformLUT(lut.axes, lut.tab6.astype(np.float32), lut.tab7.astype(np.float32), lut.config,
                      lut.config_hash, validation=lut.validation)
    # the sidecar key "p2_6_prbs9_tau_0p15" is kept as it is - the committed artefact uses it
    lut.validation["p2_6_prbs9_tau_0p15"] = {k: v for k, v in validation_prbs_mean_correction(0.15).items()
                                              if k != "c_mean"}
    lut.validation["interpolation"] = validation_lut_interpolation_accuracy(lut, n_random=args.n_random)
    lut.validation["interpolation_practical"] = validation_lut_interpolation_accuracy(lut, n_random=args.n_random // 2, seed=8,
                                                                    practical=True)
    lut.validation["validation_seconds"] = round(time.time() - t1, 1)
    print(json.dumps({k: v for k, v in lut.validation.items() if k != "pattern_stats"}, indent=1), flush=True)
    # save the validated table and report its size in MB.
    data_path, sidecar_path = lut.io_save_artifact(name)
    print(f"wrote {data_path} ({data_path.stat().st_size / 1e6:.2f} MB) and {sidecar_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(io_run_lut_command())
