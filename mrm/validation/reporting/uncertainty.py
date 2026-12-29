# Run sampled devices and estimate how uncertain inputs affect the requested measurements.
from __future__ import annotations

import tempfile
import time
from pathlib import Path
from typing import Callable

import numpy as np

from mrm.validation import sensitivity
from mrm.validation.reporting.definitions import (
    SENS_CONTROLLER,
    SENS_METRICS,
    SENS_TOP,
)
from mrm.validation.reporting.provenance import (
    _io_load_cfg,
    _io_log_to_stderr,
    _packing_part_meta,
    io_validation_input_hashes,
)


# computed part - sensitivity (section 4)
# build experiment YAML for `B` sensitivity worlds on `preset`.
# run pi_lock_c with scenario A1, a warm start, self reference and metrics only.
# Score one aggressor period after 5 ms of start-up.
# this is the compare_locks protocol for one controller.
# `first_world` is the first row in the full design.
# offset every seed base by that row so design row i always uses noise seed 300 + i, for any chunk size.
def _assembly_sensitivity_experiment_yaml(
    preset: str,  # preset = device (1) - preset that the experiment extends - type str
    B: int,  # B = worlds (1) - number of sensitivity worlds in this experiment - type int scalar
    first_world: int = 0,  # first_world = row (1) - first row of this experiment in the full design - type int scalar
) -> str:  # return = experiment (1) - YAML text for one sensitivity experiment - type str
    # offset every seed base by the first design row.
    s = int(first_world)
    # write the compare_locks protocol for one controller with the offset seeds.
    return "\n".join([
        f"extends: {preset}",
        "meta: {name: report_sensitivity, kind: experiment}",
        f"controller: {{name: {SENS_CONTROLLER}, params: {{}}}}",
        "scenario: {name: a1, params: {phase_s: 0.06535}}",
        "metrics: {lock_threshold_pm: 5.0, hysteresis_pm: 1.0}",
        "experiment:",
        "  kind: mc",
        "  duration_s: 0.1357",
        f"  n_mc: {int(B)}",
        f"  seeds: {{device: {100 + s}, uncertainty: {200 + s}, noise: {300 + s}, scenario: {400 + s}}}",
        "  uncertainty: lhs",
        '  variation: "off"',
        "  start: warm",
        "  score_from_s: 0.005",
        "  self_reference: {duration_s: 0.02, window_s: 0.005}",
        ""])


# Suppress the inner run's log because the caller reports elapsed time and world indices per chunk.
def _helper_ignore_case_log(
    message: str,  # message = text (1) - one case-level line from the experiment runner - type str
) -> None:  # return = None - leave printing to the outer study - type None
    pass


# return world-summary arrays for the sensitivity design `U` with shape (B, D).
# B is the number of worlds.
# D is the number of uncertainty entries.
# each returned metric has shape (B,).
# run at most `chunk` worlds per Plant.
# check each injected design against realize's draws before running it.
# each chunk is a separate experiment.
# offset its seed bases by its first row index so every design row keeps the same seeds for any chunk size.
# axes - B = worlds, D = uncertainty entries.
def assembly_world_summaries(
    preset: str,  # preset = device (1) - preset that every chunk experiment extends - type str
    U: np.ndarray,  # U = design (u-space) - prior coordinates of every world - type ndarray, shape (B, D)
    *,
    chunk: int = 256,  # chunk = worlds per run (1) - largest number of worlds in one experiment - type int scalar
    n_threads: int = 4,  # n_threads = threads (1) - kernel threads for each experiment - type int scalar
    log: Callable[[str], None] = _io_log_to_stderr,  # log = progress (1) - callback that receives progress messages - type Callable[[str], None]
) -> dict[str, np.ndarray]:  # return = summaries (metric units) - world-summary arrays keyed by metric, each of shape (B,) - type dict[str, np.ndarray]
    from mrm.sim import experiment
    space = sensitivity.UncertaintySpace(_io_load_cfg(preset))
    out: dict[str, list] = {}
    # write each chunk experiment to a temporary directory.
    with tempfile.TemporaryDirectory(prefix="mrm_report_") as td:
        # run at most chunk worlds per experiment.
        for i0 in range(0, U.shape[0], chunk):
            # take the next chunk of design rows.
            U_chunk = U[i0:i0 + chunk]
            check = sensitivity.validation_check_injection(space, U_chunk)
            # stop before running a design that does not reach realize.
            if not check["ok"]:
                raise RuntimeError(f"injected design does not reach realize: {check['mismatches'][:3]}")
            # f is the chunk's experiment file, named by its first row, which also offsets its seed bases.
            f = Path(td) / f"sens_{i0}.yaml"
            f.write_text(_assembly_sensitivity_experiment_yaml(preset, U_chunk.shape[0], first_world=i0))
            t1 = time.perf_counter()
            # inject this chunk's design while the experiment runs.
            with sensitivity.assembly_use_world_design(U_chunk):
                # Keep every injected design row in this Plant. Subdividing the batch would change the Latin hypercube.
                res = experiment.io_run_experiment(str(f), write=False, log=_helper_ignore_case_log,
                                     options={"n_threads": int(n_threads),
                                              "max_worlds_per_plant": U_chunk.shape[0]})
            # append each world-summary array to its metric.
            for k, v in res.summary["world_summary"].items():
                out.setdefault(k, []).append(np.asarray(v, float))
            # report the chunk's row range and wall time in s.
            log(f"  worlds {i0}..{i0 + U_chunk.shape[0] - 1}: {time.perf_counter() - t1:.0f} s")
    # join the chunks of each metric in design row order.
    return {k: np.concatenate(v) for k, v in out.items()}


# apply the metric transform from `SENS_METRICS` - None or "log10(1+x)".
def _helper_apply_transform(
    x: np.ndarray,  # x = values (metric units) - metric value of each world - type ndarray, length of the world list
    tr: str | None,  # tr = transform (1) - None or 'log10(1+x)' from SENS_METRICS - type str | None
) -> np.ndarray:  # return = values (transformed metric units) - transformed metric value of each world - type float ndarray, same size as x
    # apply log10(1 + x) when that transform is requested.
    if tr == "log10(1+x)":
        return np.log10(1.0 + np.asarray(x, float))
    # otherwise return the values as floats.
    return np.asarray(x, float)


# compute tornado responses, then Sobol indices for the most sensitive uncertainty entries.
# move one free entry at a time to its `EntryAxis.helper_tornado_points`.
# keep the other entries nominal.
# `sensitivity.helper_screen_top` selects `top` entries by their largest normalized metric swing.
# Saltelli first-order and Jansen total indices then use those entries' prior coordinates in u-space.
# keep the other entries nominal.
# `n_base` base rows give (top + 2) * n_base worlds.
# the binned first-order estimate uses the 2 * n_base independent A and B rows.
# append `n_rep` nominal replicates to the tornado design to measure metric noise variance.
# Row indices set noise seeds in `assembly_world_summaries`, so a Saltelli row and its AB_i partner have different noise.
# retain the raw world values so the indices can be computed again.
def assembly_sensitivity_study(
    preset: str,  # preset = device (1) - preset whose uncertainty entries are moved - type str
    *,
    n_base: int = 128,  # n_base = base rows (1) - Saltelli base rows, giving (top + 2) * n_base Sobol worlds - type int scalar
    top: int = SENS_TOP,  # top = entries (1) - number of screened entries that receive Sobol indices - type int scalar
    seed: int = 20261010,  # seed = seed (1) - random seed for the Sobol design and the bootstrap - type int scalar
    chunk: int = 256,  # chunk = worlds per run (1) - largest number of worlds in one experiment - type int scalar
    n_threads: int = 4,  # n_threads = threads (1) - kernel threads for each experiment - type int scalar
    n_boot: int = 500,  # n_boot = resamples (1) - bootstrap resamples for the index intervals - type int scalar
    n_rep: int = 8,  # n_rep = replicates (1) - nominal replicates appended to measure metric noise variance - type int scalar
    log: Callable[[str], None] = _io_log_to_stderr,  # log = progress (1) - callback that receives progress messages - type Callable[[str], None]
) -> dict:  # return = study (mixed units) - meta, entries, tornado and Sobol results and the raw world values - type dict
    t0 = time.perf_counter()
    space = sensitivity.UncertaintySpace(_io_load_cfg(preset))
    u0 = space.helper_nominal_u()
    labels, rows = [("nominal", "nominal")], [u0]          # (entry, tornado point label) per world
    # move one free entry at a time to its tornado points.
    for i, n in enumerate(space.names):
        # a pinned entry is not free to move.
        if space.axes[n].pinned is not None:
            continue
        # add one row per tornado point with the other entries nominal.
        for point_label, u in space.axes[n].helper_tornado_points():
            row = u0.copy()
            row[i] = u
            rows.append(row)
            labels.append((n, point_label))
    n_tornado = len(rows)
    rows += [u0] * int(n_rep)                          # nominal replicates vary noise through the world index
    U_tornado = np.vstack(rows)
    # evaluate the tornado rows and the replicates.
    log(f"tornado: {n_tornado} worlds + {n_rep} nominal replicates")
    tornado_worlds = assembly_world_summaries(preset, U_tornado, chunk=chunk, n_threads=n_threads, log=log)
    metrics = [m for m, _, _ in SENS_METRICS]
    # the base world is the nominal world in row 0.
    base = {m: float(tornado_worlds[m][0]) for m in metrics}
    tornado_pts = []
    # describe each tornado point and its metric values.
    for j, (entry, point_label) in enumerate(labels[1:], start=1):
        # a hypothesis point is named by its choice label.
        if space.axes[entry].kind == "hypothesis":
            desc = point_label
        else:
            # any other point also shows the value its u coordinate describes.
            desc = f"{point_label} ({space.helper_describe(entry, U_tornado[j, space.names.index(entry)])})"
        tornado_pts.append((entry, desc, {m: float(tornado_worlds[m][j]) for m in metrics}))
    tornado = sensitivity.helper_tornado_table(base, tornado_pts, metrics)
    # select top entries by their largest normalized metric swing.
    top_entries = sensitivity.helper_screen_top(tornado, top)
    log(f"Sobol over {top_entries}")
    # build the Saltelli design over the screened entries.
    A, B = sensitivity.helper_sobol_design(len(top_entries), n_base, seed=seed)
    X_stack = sensitivity.packing_saltelli_stack(A, B)
    # keep the other entries nominal in every Sobol row.
    U_sobol = np.tile(u0[None, :], (X_stack.shape[0], 1))
    # place the design columns of the screened entries.
    for c, n in enumerate(top_entries):
        U_sobol[:, space.names.index(n)] = X_stack[:, c]
    t2 = time.perf_counter()
    sobol_worlds = assembly_world_summaries(preset, U_sobol, chunk=chunk, n_threads=n_threads, log=log)
    # evaluate indices for each metric from the Sobol worlds.
    sobol_by_metric = {}
    d = len(top_entries)
    X_ab = np.vstack([A, B])                           # the independent rows, for the binned estimate
    # pass the cdf of a hypothesis entry as bin edges, and None for any other entry.
    edges = [space.axes[n].cdf if space.axes[n].kind == "hypothesis" else None for n in top_entries]
    replicate_rows = [0] + list(range(n_tornado, n_tornado + int(n_rep)))     # nominal world and its replicates
    # estimate the indices of each metric.
    for m, unit, tr in SENS_METRICS:
        y = _helper_apply_transform(sobol_worlds[m], tr)
        fA, fB, fAB = sensitivity.packing_split_stack(y, n_base, d)
        # keep base rows whose A, B and every AB_i value are finite, and count the dropped rows.
        good = np.isfinite(fA) & np.isfinite(fB) & np.all(np.isfinite(fAB), axis=0)
        entry = {"transform": tr, "n_rows_dropped_nonfinite": int((~good).sum())}
        # Eight paired rows are this report’s minimum for attempting a bootstrap. The interval still shows sampling uncertainty.
        if good.sum() >= 8:
            # Saltelli first-order and Jansen total indices with bootstrap intervals.
            res = sensitivity.helper_sobol_indices(fA[good], fB[good], fAB[:, good], names=top_entries, n_boot=n_boot,
                                            seed=seed)
            entry.update(res.to_dict())
            # the binned first-order estimate uses the 2 * n_base independent A and B rows.
            y_ab = np.r_[fA, fB]
            finite = np.isfinite(y_ab)
            binned = sensitivity.helper_given_data_first_order(X_ab[finite], y_ab[finite], edges=edges, n_boot=n_boot,
                                                        seed=seed)
            # store the binned estimates, their intervals and bin counts as plain lists.
            entry["s1_binned"] = [float(x) for x in binned["s1"]]
            entry["s1_binned_ci"] = [[float(a), float(b)] for a, b in binned["s1_ci"]]
            entry["s1_binned_n_bins"] = list(binned["n_bins"])
            replicate_y = _helper_apply_transform(tornado_worlds[m][replicate_rows], tr)
            # measure the noise variance from the nominal replicates when there are any and all are finite.
            noise_var = (float(np.var(replicate_y, ddof=1)) if n_rep > 0 and np.all(np.isfinite(replicate_y))
                         else float("nan"))
            entry["noise_variance"] = noise_var
            # Compare variation at the nominal device with variation across devices. Their ratio is a diagnostic
            # for noise at the nominal point and can exceed one for finite samples or device-dependent noise.
            entry["noise_share"] = noise_var / float(entry["variance"]) if entry["variance"] > 0 else float("nan")
        else:
            # fewer finite rows leave the indices uncomputed.
            entry["notes"] = ["fewer than 8 finite base rows: not computed"]
        sobol_by_metric[m] = entry
    supply_limited = sobol_worlds.get("warm_start_supply_limited")
    # retain the raw world values so the indices can be computed again.
    return {"meta": _packing_part_meta({"LIGHTMATTER_2026": preset}, t0, controller=SENS_CONTROLLER, scenario="a1 (one 130.7 ms period, "
                               "5 ms start-up)", n_tornado_worlds=int(n_tornado),
                               n_sobol_worlds=int(U_sobol.shape[0]), n_base=int(n_base), seed=int(seed),
                               chunk=int(chunk), n_threads=int(n_threads),
                               sobol_wall_s=round(time.perf_counter() - t2, 1), n_boot=int(n_boot),
                               n_noise_replicates=int(n_rep), code_sha256=io_validation_input_hashes("sensitivity")),
            "metrics": [{"key": m, "unit": u, "transform": tr} for m, u, tr in SENS_METRICS],
            "entries": {n: {"kind": space.axes[n].kind, "pinned": space.axes[n].pinned,
                            "nominal": space.axes[n].nominal,
                            "support": list(space.axes[n].helper_support) if space.axes[n].kind == "hypothesis" else None,
                            "low": space.axes[n].fields.get("low"), "high": space.axes[n].fields.get("high"),
                            "dist": space.axes[n].fields.get("dist", "uniform" if space.axes[n].kind == "interval"
                                                             else None)}
                        for n in space.names},
            "base": base, "base_world": {k: float(v[0]) for k, v in tornado_worlds.items()},
            "tornado_points": [{"entry": e, "label": lab, "values": v} for e, lab, v in tornado_pts],
            "noise_replicates": {k: [float(x) for x in np.asarray(v, float)[[0] + list(range(n_tornado,
                                                                                           n_tornado + n_rep))]]
                                 for k, v in tornado_worlds.items()},
            "sobol_worlds": {k: [float(x) for x in np.asarray(v, float)] for k, v in sobol_worlds.items()
                             if k in {m for m, _, _ in SENS_METRICS} | {"warm_start_supply_limited"}},
            "tornado": tornado, "top": top_entries, "sobol": sobol_by_metric,
            "sobol_supply_limited_frac": float(np.mean(supply_limited)) if supply_limited is not None else None,
            "tornado_supply_limited": {labels[j][0] + ":" + labels[j][1]:
                                       float(tornado_worlds["warm_start_supply_limited"][j])
                                       for j in range(len(labels))
                                       if "warm_start_supply_limited" in tornado_worlds
                                       and tornado_worlds["warm_start_supply_limited"][j] > 0}}
