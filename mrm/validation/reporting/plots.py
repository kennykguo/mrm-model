# Draw the uncertainty, measurement and parameter-identification plots in the report.
from __future__ import annotations

import math
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np

from mrm.validation.reporting.definitions import (
    C_BLUE,
    C_GREY,
    C_INK,
    C_ORANGE,
)


# charts
# load matplotlib.pyplot with the Agg backend and report style.
# keep SVG text as text.
# Fix svg.hashsalt so element ids stay stable.
# `_io_save_svg` removes date metadata.
def _helper_pyplot():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"svg.fonttype": "none", "svg.hashsalt": "mrm-validation-report", "font.size": 9,
                         "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#52514e",
                         "axes.labelcolor": "#0b0b0b", "xtick.color": "#52514e", "ytick.color": "#52514e",
                         "figure.facecolor": "white", "axes.facecolor": "white"})
    return plt


# save and close an SVG chart.
# Omit date and creator metadata so repeated renders are byte-identical.
def _io_save_svg(
    fig,
    path: Path,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, format="svg", metadata={"Date": None, "Creator": None}, bbox_inches="tight")
    import matplotlib.pyplot as plt
    plt.close(fig)


# plot scored target z values on a log axis for section 1.
# `rows` holds (target id, z, result).
def _io_chart_z(
    rows: list[tuple[str, float, str]],
    path: Path,
) -> None:
    plt = _helper_pyplot()
    rows = [r for r in rows if r[1] is not None and np.isfinite(r[1])]
    fig, ax = plt.subplots(figsize=(6.0, 0.22 * len(rows) + 0.9))
    y = np.arange(len(rows))
    z = np.array([max(r[1], 1e-3) for r in rows])
    cols = [C_BLUE if r[2] == "pass" else C_ORANGE for r in rows]
    ax.barh(y, z, color=cols, height=0.6)
    for yi, r, zi in zip(y, rows, z):
        ax.text(zi * 1.08, yi, r[2], va="center", fontsize=7, color=C_INK)
    ax.set_yticks(y, [r[0] for r in rows], fontsize=7)
    ax.invert_yaxis()
    ax.set_xscale("log")
    ax.axvline(1.0, color=C_GREY, lw=0.8)
    ax.set_xlabel("z = max |residual| / sigma (log); bar label = result against the frozen tolerance")
    _io_save_svg(fig, path)


# plot normalized Jacobian singular values against the half-prior threshold for section 3.
def _io_chart_svd(
    s: Sequence[float],
    threshold: float,
    path: Path,
) -> None:
    plt = _helper_pyplot()
    s = np.asarray(s, float)
    fig, ax = plt.subplots(figsize=(6.0, 2.6))
    k = np.arange(1, s.size + 1)
    ax.bar(k, np.maximum(s, 1e-6), color=[C_BLUE if v >= threshold else C_ORANGE for v in s], width=0.6)
    ax.axhline(threshold, color=C_INK, lw=0.8, ls="--")
    ax.text(s.size + 0.4, threshold, f" half-prior rule\n s >= {threshold:.2f}", va="center", fontsize=7)
    ax.set_yscale("log")
    ax.set_xticks(k)
    ax.set_xlabel("SVD direction")
    ax.set_ylabel("singular value (sigmas per prior half-width)")
    _io_save_svg(fig, path)


# plot the first `n` tornado rows for one metric.
# use blue below `base` and orange above.
# draw infinite ends 15 % of the finite span beyond the finite values.
def _io_chart_tornado(
    rows: list[dict],
    base: float,
    title: str,
    path: Path,
    n: int = 12,
) -> None:
    plt = _helper_pyplot()
    rows = rows[:n]
    fig, ax = plt.subplots(figsize=(6.0, 0.3 * len(rows) + 0.9))
    y = np.arange(len(rows))
    finite_vals = ([v for r in rows for v in (r["lo"], r["hi"]) if np.isfinite(v)]
                   + ([base] if np.isfinite(base) else []))
    span = (max(finite_vals) - min(finite_vals)) if finite_vals else 1.0
    cap_hi = (max(finite_vals) + 0.15 * span) if finite_vals else 1.0
    cap_lo = (min(finite_vals) - 0.15 * span) if finite_vals else 0.0
    for yi, r in zip(y, rows):
        lo = r["lo"] if np.isfinite(r["lo"]) else cap_lo
        hi = r["hi"] if np.isfinite(r["hi"]) else cap_hi
        if np.isfinite(base):
            ax.barh(yi, base - lo, left=lo, color=C_BLUE, height=0.6)
            ax.barh(yi, hi - base, left=base, color=C_ORANGE, height=0.6)
        else:
            ax.barh(yi, hi - lo, left=lo, color=C_GREY, height=0.6)
        lab = (f"  {r['lo_label']} to {r['hi_label']}" + (" (inf)" if not np.isfinite(r["hi"]) else "")
               if r["swing"] != 0 else "  no effect")
        ax.text(max(hi, base) if np.isfinite(base) else hi, yi, lab, va="center", fontsize=6.5, color=C_INK)
    if np.isfinite(base):
        ax.axvline(base, color=C_INK, lw=0.8)
    ax.set_yticks(y, [r["entry"] for r in rows], fontsize=7)
    ax.invert_yaxis()
    ax.set_xlabel(title)
    ax.margins(x=0.45)
    _io_save_svg(fig, path)


# plot total ST and first-order S1 indices with one panel per metric.
# show the ST confidence interval.
# use binned S1 when available.
def _io_chart_sobol(
    sobol: Mapping[str, Mapping],
    names: Sequence[str],
    path: Path,
) -> None:
    plt = _helper_pyplot()
    metrics = [m for m in sobol if "st" in sobol[m]]
    if not metrics:
        return
    ncol = min(3, len(metrics))
    nrow = int(math.ceil(len(metrics) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(2.3 * ncol + 1.6, (0.3 * len(names) + 1.0) * nrow), sharey=True,
                             squeeze=False)
    for ax in axes.ravel()[len(metrics):]:
        ax.set_visible(False)
    axes = axes.ravel()
    y = np.arange(len(names))
    for ax, m in zip(axes, metrics):
        entry = sobol[m]
        st = np.array([np.nan if v is None else v for v in entry["st"]], float)
        s1 = np.array([np.nan if v is None else v for v in entry.get("s1_binned", entry["s1"])], float)
        ax.barh(y + 0.18, np.clip(st, 0, None), height=0.34, color=C_ORANGE, label="total ST")
        ax.barh(y - 0.18, np.clip(s1, 0, None), height=0.34, color=C_BLUE,
                label="first order S1" + (" (binned)" if "s1_binned" in entry else ""))
        ci = np.array([[np.nan if v is None else v for v in r] for r in entry["st_ci"]], float)
        ax.errorbar(np.clip(st, 0, None), y + 0.18, xerr=np.abs(np.vstack([st - ci[:, 0], ci[:, 1] - st])),
                    fmt="none", ecolor=C_INK, lw=0.6)
        ax.set_title(m + (f"\n({entry['transform']})" if entry.get("transform") else ""), fontsize=7)
        ax.set_xlim(0, 1.05)
    for r in range(nrow):
        axes[r * ncol].set_yticks(y, list(names), fontsize=7)
    axes[0].invert_yaxis()
    axes[0].legend(fontsize=6.5, loc="lower right", frameon=False)
    fig.tight_layout()
    _io_save_svg(fig, path)
