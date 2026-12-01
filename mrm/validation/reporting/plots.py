# Draw the uncertainty, measurement and parameter-identification plots in the report.
from __future__ import annotations

import math
from pathlib import Path
from types import ModuleType
from typing import Mapping, Sequence

import numpy as np
from matplotlib.figure import Figure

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
def _helper_pyplot() -> ModuleType:  # return = plt (1) - matplotlib.pyplot with the Agg backend and report style - type ModuleType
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
    fig: Figure,  # fig = figure (1) - matplotlib figure to write and then close - type Figure
    path: Path,  # path = chart (1) - SVG destination whose parent folders are created when missing - type Path
) -> None:  # return = None - write the SVG file and release the figure - type None
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, format="svg", metadata={"Date": None, "Creator": None}, bbox_inches="tight")
    import matplotlib.pyplot as plt
    plt.close(fig)


# plot scored target z values on a log axis for section 1.
# `rows` holds (target id, z, result).
def _io_chart_z(
    rows: list[tuple[str, float | None, str]],  # rows = bars (1) - target id, z = max |residual| / sigma and result for each scored target - type list[tuple[str, float | None, str]]
    path: Path,  # path = chart (1) - SVG destination - type Path
) -> None:  # return = None - write the z chart to path - type None
    plt = _helper_pyplot()
    # keep only rows with a finite z value.
    rows = [r for r in rows if r[1] is not None and np.isfinite(r[1])]
    # grow the figure height with the number of bars.
    fig, ax = plt.subplots(figsize=(6.0, 0.22 * len(rows) + 0.9))
    y = np.arange(len(rows))
    # floor z at 1e-3 so every bar has a length on the log axis.
    z = np.array([max(r[1], 1e-3) for r in rows])
    # colour passing targets blue and every other result orange.
    cols = [C_BLUE if r[2] == "pass" else C_ORANGE for r in rows]
    ax.barh(y, z, color=cols, height=0.6)
    # write each result beside its bar.
    for yi, r, zi in zip(y, rows, z):
        # place the label just past the end of the bar.
        ax.text(zi * 1.08, yi, r[2], va="center", fontsize=7, color=C_INK)
    # list targets from the top, on a log z axis with a grey line at z = 1.
    ax.set_yticks(y, [r[0] for r in rows], fontsize=7)
    ax.invert_yaxis()
    ax.set_xscale("log")
    ax.axvline(1.0, color=C_GREY, lw=0.8)
    ax.set_xlabel("z = max |residual| / sigma (log); bar label = result against the frozen tolerance")
    _io_save_svg(fig, path)


# plot normalized Jacobian singular values against the half-prior threshold for section 3.
def _io_chart_svd(
    s: Sequence[float],  # s = singular values (sigmas per prior half-width) - normalized Jacobian singular values in SVD order - type Sequence[float]
    threshold: float,  # threshold = s_min (sigmas per prior half-width) - smallest singular value that passes the half-prior rule - type float scalar
    path: Path,  # path = chart (1) - SVG destination - type Path
) -> None:  # return = None - write the singular-value chart to path - type None
    plt = _helper_pyplot()
    s = np.asarray(s, float)
    fig, ax = plt.subplots(figsize=(6.0, 2.6))
    # number the SVD directions from 1.
    k = np.arange(1, s.size + 1)
    # floor bars at 1e-6 for the log axis, and colour directions at or above the threshold blue.
    ax.bar(k, np.maximum(s, 1e-6), color=[C_BLUE if v >= threshold else C_ORANGE for v in s], width=0.6)
    # draw the threshold as a dashed line labelled at the right of the last bar.
    ax.axhline(threshold, color=C_INK, lw=0.8, ls="--")
    ax.text(s.size + 0.4, threshold, f" half-prior rule\n s >= {threshold:.2f}", va="center", fontsize=7)
    ax.set_yscale("log")
    ax.set_xticks(k)
    ax.set_xlabel("SVD direction")
    # label the axes and save the chart.
    ax.set_ylabel("singular value (sigmas per prior half-width)")
    _io_save_svg(fig, path)


# plot the first `n` tornado rows for one metric.
# use blue below `base` and orange above.
# draw infinite ends 15 % of the finite span beyond the finite values.
def _io_chart_tornado(
    rows: list[dict],  # rows = tornado (metric units) - entry, lo, hi, lo_label, hi_label and swing for each moved entry - type list[dict]
    base: float,  # base = nominal (metric units) - metric value of the nominal world, or NaN when it is undefined - type float scalar
    title: str,  # title = axis label (1) - metric name, unit and colour legend for the x axis - type str
    path: Path,  # path = chart (1) - SVG destination - type Path
    n: int = 12,  # n = rows shown (1) - number of leading rows to draw - type int scalar
) -> None:  # return = None - write the tornado chart to path - type None
    plt = _helper_pyplot()
    rows = rows[:n]
    # grow the figure height with the number of rows.
    fig, ax = plt.subplots(figsize=(6.0, 0.3 * len(rows) + 0.9))
    y = np.arange(len(rows))
    # collect the finite row ends and a finite base to set the axis span.
    finite_vals = ([v for r in rows for v in (r["lo"], r["hi"]) if np.isfinite(v)]
                   + ([base] if np.isfinite(base) else []))
    # use the finite span to place infinite ends, or a unit span when no value is finite.
    span = (max(finite_vals) - min(finite_vals)) if finite_vals else 1.0
    # draw an infinite high end 15 % of the span above the largest finite value, or at 1.
    cap_hi = (max(finite_vals) + 0.15 * span) if finite_vals else 1.0
    # draw an infinite low end 15 % of the span below the smallest finite value, or at 0.
    cap_lo = (min(finite_vals) - 0.15 * span) if finite_vals else 0.0
    # draw one horizontal bar per entry.
    for yi, r in zip(y, rows):
        # replace an infinite low end with the low cap.
        lo = r["lo"] if np.isfinite(r["lo"]) else cap_lo
        # replace an infinite high end with the high cap.
        hi = r["hi"] if np.isfinite(r["hi"]) else cap_hi
        # split the bar at a finite base - blue below and orange above.
        if np.isfinite(base):
            # the blue part spans lo to base and the orange part spans base to hi.
            ax.barh(yi, base - lo, left=lo, color=C_BLUE, height=0.6)
            ax.barh(yi, hi - base, left=base, color=C_ORANGE, height=0.6)
        else:
            # without a finite base, draw the whole range in grey.
            ax.barh(yi, hi - lo, left=lo, color=C_GREY, height=0.6)
        # name both ends and mark an infinite high end, or state that a zero swing has no effect.
        lab = (f"  {r['lo_label']} to {r['hi_label']}" + (" (inf)" if not np.isfinite(r["hi"]) else "")
               if r["swing"] != 0 else "  no effect")
        # place the label after the right end of the drawn bar.
        ax.text(max(hi, base) if np.isfinite(base) else hi, yi, lab, va="center", fontsize=6.5, color=C_INK)
    # mark a finite base with a vertical line.
    if np.isfinite(base):
        ax.axvline(base, color=C_INK, lw=0.8)
    # list entries from the top and leave room for the end labels.
    ax.set_yticks(y, [r["entry"] for r in rows], fontsize=7)
    ax.invert_yaxis()
    ax.set_xlabel(title)
    ax.margins(x=0.45)
    _io_save_svg(fig, path)


# plot total ST and first-order S1 indices with one panel per metric.
# show the ST confidence interval.
# use binned S1 when available.
def _io_chart_sobol(
    sobol: Mapping[str, Mapping],  # sobol = indices (1) - st, s1, st_ci, optional s1_binned and transform for each metric - type Mapping[str, Mapping]
    names: Sequence[str],  # names = entries (1) - uncertainty entries in the order of each index list - type Sequence[str]
    path: Path,  # path = chart (1) - SVG destination - type Path
) -> None:  # return = None - write the Sobol chart to path, or nothing when no metric has ST indices - type None
    plt = _helper_pyplot()
    metrics = [m for m in sobol if "st" in sobol[m]]
    # there is no panel to draw when no metric has ST indices.
    if not metrics:
        return
    # lay out at most three panels per row.
    ncol = min(3, len(metrics))
    nrow = int(math.ceil(len(metrics) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(2.3 * ncol + 1.6, (0.3 * len(names) + 1.0) * nrow), sharey=True,
                             squeeze=False)
    # hide panels beyond the number of metrics.
    for ax in axes.ravel()[len(metrics):]:
        ax.set_visible(False)
    axes = axes.ravel()
    y = np.arange(len(names))
    # draw one panel per metric.
    for ax, m in zip(axes, metrics):
        entry = sobol[m]
        # convert missing ST indices to NaN.
        st = np.array([np.nan if v is None else v for v in entry["st"]], float)
        # use binned S1 when available, with missing indices as NaN.
        s1 = np.array([np.nan if v is None else v for v in entry.get("s1_binned", entry["s1"])], float)
        # draw ST above and S1 below each entry row, clipping negative estimates at zero.
        ax.barh(y + 0.18, np.clip(st, 0, None), height=0.34, color=C_ORANGE, label="total ST")
        # name the S1 bars as binned when the binned estimate is drawn.
        ax.barh(y - 0.18, np.clip(s1, 0, None), height=0.34, color=C_BLUE,
                label="first order S1" + (" (binned)" if "s1_binned" in entry else ""))
        # read the ST confidence interval with missing bounds as NaN.
        ci = np.array([[np.nan if v is None else v for v in r] for r in entry["st_ci"]], float)
        # show the interval as error bars around the drawn ST value.
        ax.errorbar(np.clip(st, 0, None), y + 0.18, xerr=np.abs(np.vstack([st - ci[:, 0], ci[:, 1] - st])),
                    fmt="none", ecolor=C_INK, lw=0.6)
        # add the metric transform to the title when one was applied.
        ax.set_title(m + (f"\n({entry['transform']})" if entry.get("transform") else ""), fontsize=7)
        ax.set_xlim(0, 1.05)
    # name the entries on the first panel of each row.
    for r in range(nrow):
        # the first panel of row r has flat index r * ncol.
        axes[r * ncol].set_yticks(y, list(names), fontsize=7)
    # list entries from the top and place the legend on the first panel.
    axes[0].invert_yaxis()
    axes[0].legend(fontsize=6.5, loc="lower right", frameon=False)
    fig.tight_layout()
    _io_save_svg(fig, path)
