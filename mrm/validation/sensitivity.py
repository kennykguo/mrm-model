# measure which uncertain inputs move outputs and which parameter combinations data constrain.
# `helper_tornado_table` changes one uncertainty entry at a time.
# Sobol analysis then splits output variance among selected inputs, including their interactions.
# `validation_identifiability` instead uses a normalized Jacobian to screen parameters that calibration data may constrain.
# this module reads no target files and runs no engine.
# callers supply model evaluations.
# `helper_sobol_design` draws A and B.
# `packing_saltelli_stack` adds AB_i, which is A with column i from B.
# evaluate all rows, then use `packing_split_stack` and `helper_sobol_indices`.
# with V = Var([f_A, f_B]), the estimators are S_i = mean(f_B (f_AB_i - f_A)) / V and ST_i = mean((f_A - f_AB_i)^2) / (2 V).
# bootstrap resampling keeps corresponding rows together.
# `helper_given_data_first_order` provides a binned check that can miss smooth variation within each bin.
# indices depend on the declared input distributions.
# hypothesis weights set how often discrete choices occur.
# UncertaintySpace maps uniforms to the same draws as realize.
# assembly_use_world_design temporarily supplies a chosen design, and validation_check_injection verifies the actual draws.
# Jacobian residuals use sigmas and parameters use prior half-widths.
# a singular value of about 3.92 gives a linearized 95 percent interval half the prior width.
# this is only a necessary screen.
# full profile likelihoods and the calibration decision gates are still required.
from __future__ import annotations

import contextlib
import math
import warnings
from dataclasses import dataclass, field
from typing import Any, Iterator, Mapping, Sequence

import numpy as np
from mrm.params.realization.world_design import LHS_CLIP, assembly_use_world_design
from mrm.params.realization.distributions import helper_uncertainty_quantile, helper_uncertainty_rank
from mrm.params.configuration.entries import UncertaintyEntry
from mrm.params.configuration.records import Config

__all__ = ["SobolResult", "helper_sobol_design", "packing_saltelli_stack", "packing_split_stack", "helper_sobol_indices",
           "helper_given_data_first_order", "helper_ishigami",
           "helper_ishigami_indices", "EntryAxis", "UncertaintySpace", "assembly_use_world_design", "validation_check_injection",
           "helper_tornado_table", "helper_screen_top", "validation_identifiability", "HALF_PRIOR_SINGULAR_VALUE", "LHS_CLIP"]

# 97.5 % quantile of the standard normal - the half-width of a two-sided 95 % interval, in sigmas
_Z_95 = 1.959963984540054
# singular value (sigmas per prior half-width) at which a direction's 95 % half-width is 0.5 prior half-widths, that is, its 95 % interval is half the prior range (the half-prior rule)
HALF_PRIOR_SINGULAR_VALUE = _Z_95 / 0.5


# Sobol indices
# first-order (`s1`) and total (`st`) Sobol indices, (d,) each, with bootstrap intervals (d, 2) each.
# `variance` and `mean` are of the model output over the A and B rows.
# `n` is the number of base rows, `n_boot` the number of bootstrap resamples and `conf` the interval level (0.95 for 95 %).
@dataclass
class SobolResult:
    names: list[str]
    s1: np.ndarray
    st: np.ndarray
    s1_ci: np.ndarray
    st_ci: np.ndarray
    variance: float
    mean: float
    n: int
    n_boot: int
    conf: float
    notes: list[str] = field(default_factory=list)

    # jSON-ready form (a non-finite index becomes None).
    def to_dict(
        self: SobolResult,  # self = result (1) - Sobol indices, intervals and design sizes - type SobolResult
    ) -> dict:  # return = record (1) - JSON-ready mapping of the fields, with None for each non-finite value - type dict
        return {"names": list(self.names), "s1": _helper_finite_list(self.s1), "st": _helper_finite_list(self.st),
                "s1_ci": [_helper_finite_list(r) for r in np.asarray(self.s1_ci)],
                "st_ci": [_helper_finite_list(r) for r in np.asarray(self.st_ci)],
                "variance": float(self.variance), "mean": float(self.mean), "n": int(self.n),
                "n_boot": int(self.n_boot), "conf": float(self.conf), "notes": list(self.notes)}


# flatten values to floats, with None for each non-finite value.
def _helper_finite_list(
    x: np.ndarray,  # x = values (1) - index estimates or interval ends of any shape - type float64 ndarray
) -> list[float | None]:  # return = values (1) - flattened floats with None for each non-finite value - type list[float | None]
    # standard JSON has no NaN or infinity, so a non-finite value becomes None.
    return [None if not np.isfinite(v) else float(v) for v in np.asarray(x, float).ravel()]


# base matrices A and B, (n, d) each, from one scrambled Sobol sequence of dimension 2 d.
# a is the first d columns and B the last d.
# `n` should be a power of 2 (scipy warns otherwise. the warning is silenced here).
def helper_sobol_design(
    d: int,  # d = d (1) - number of input dimensions - type int
    n: int,  # n = n (rows) - number of base rows, ideally a power of 2 - type int
    *,
    seed: int = 0,  # seed = seed (1) - scrambling seed of the Sobol sequence - type int
    scramble: bool = True,  # scramble = scramble (1) - whether to scramble the Sobol sequence - type bool
) -> tuple[
    np.ndarray,  # return[0] = A (1) - first base matrix of uniforms from the first d sequence columns, shape (n, d) - type float64 ndarray
    np.ndarray,  # return[1] = B (1) - second base matrix of uniforms from the last d sequence columns, shape (n, d) - type float64 ndarray
]:
    from scipy.stats import qmc
    # a design needs at least one input and two rows.
    if d < 1 or n < 2:
        raise ValueError("sobol_design needs d >= 1 and n >= 2")
    # The paired matrices share a Sobol draw. SciPy reports when the requested row count loses its balance guarantee.
    x = qmc.Sobol(d=2 * d, scramble=scramble, seed=seed).random(n)
    return (
        x[:, :d],
        x[:, d:],
    )


# rows [A. B. AB_1. .... AB_d], shape (n (d + 2), d).
# AB_i is A with column i taken from B.
def packing_saltelli_stack(
    A: np.ndarray,  # A = A (1) - first base matrix of uniforms, shape (n, d) - type float64 ndarray
    B: np.ndarray,  # B = B (1) - second base matrix of uniforms, shape (n, d) - type float64 ndarray
) -> np.ndarray:  # return = rows (1) - stacked rows [A, B, AB_1, ..., AB_d], shape (n (d + 2), d) - type float64 ndarray
    A = np.asarray(A, float)
    B = np.asarray(B, float)
    # AB_i swaps one column between matching rows, so A and B must share one (n, d) shape.
    if A.shape != B.shape or A.ndim != 2:
        raise ValueError("A and B must be (n, d) of the same shape")
    n, d = A.shape
    blocks = [A, B]
    # AB_i is A with column i taken from B.
    for i in range(d):
        ab = A.copy()
        ab[:, i] = B[:, i]
        blocks.append(ab)
    return np.vstack(blocks)


# split the model values on the `packing_saltelli_stack` rows into f_A (n,), f_B (n,) and f_AB (d, n).
def packing_split_stack(
    y: np.ndarray,  # y = f (metric unit) - model values on the packing_saltelli_stack rows, length n (d + 2) - type float64 ndarray
    n: int,  # n = n (rows) - number of base rows - type int
    d: int,  # d = d (1) - number of input dimensions - type int
) -> tuple[
    np.ndarray,  # return[0] = f_A (metric unit) - values on the A rows, shape (n,) - type float64 ndarray
    np.ndarray,  # return[1] = f_B (metric unit) - values on the B rows, shape (n,) - type float64 ndarray
    np.ndarray,  # return[2] = f_AB (metric unit) - values on the AB_i rows, shape (d, n) - type float64 ndarray
]:
    y = np.asarray(y, float).ravel()
    # the stack has n rows each for A, B and the d matrices AB_i.
    if y.size != n * (d + 2):
        raise ValueError(f"expected {n * (d + 2)} values, got {y.size}")
    # the A rows come first, then the B rows, then each AB_i block of n rows.
    return (
        y[:n],
        y[n:2 * n],
        y[2 * n:].reshape(d, n),
    )


# saltelli (2010) first-order and Jansen (1999) total indices, with percentile bootstrap intervals.
# `fA`, `fB` — (n,) model values on the A and B rows.
# `fAB` — (d, n) model values on the AB_i rows.
# the values must be finite (transform a metric that can be infinite before the call).
# a zero output variance gives NaN indices and a note.
def helper_sobol_indices(
    fA: np.ndarray,  # fA = f_A (metric unit) - model values on the A rows, length n - type float64 ndarray
    fB: np.ndarray,  # fB = f_B (metric unit) - model values on the B rows, length n - type float64 ndarray
    fAB: np.ndarray,  # fAB = f_AB (metric unit) - model values on the AB_i rows, shape (d, n) - type float64 ndarray
    *,
    names: Sequence[str] | None = None,  # names = names (1) - input names in column order, or None for x1 to xd - type Sequence[str] or None
    n_boot: int = 500,  # n_boot = resamples (1) - number of bootstrap resamples, 0 for no intervals - type int
    conf: float = 0.95,  # conf = level (1) - interval level, 0.95 for 95 percent - type float
    seed: int = 0,  # seed = seed (1) - bootstrap random seed - type int
) -> SobolResult:  # return = result (1) - first-order and total indices with bootstrap intervals - type SobolResult
    fA = np.asarray(fA, float).ravel()
    fB = np.asarray(fB, float).ravel()
    fAB = np.asarray(fAB, float)
    n = fA.size
    # the A, B and AB_i values must cover the same n base rows.
    if fB.size != n or fAB.ndim != 2 or fAB.shape[1] != n:
        raise ValueError("fA, fB must be (n,) and fAB (d, n)")
    # the values must be finite, so a metric that can be infinite is transformed before the call.
    if not (np.all(np.isfinite(fA)) and np.all(np.isfinite(fB)) and np.all(np.isfinite(fAB))):
        raise ValueError("sobol_indices needs finite model values (transform inf/NaN first)")
    d = fAB.shape[0]
    # unnamed inputs are labelled x1 to xd.
    names = list(names) if names is not None else [f"x{i + 1}" for i in range(d)]
    s1, st, variance = _helper_saltelli_jansen(fA, fB, fAB)
    notes = []
    # a zero output variance gives NaN indices, so the result carries a note.
    if not variance > 0.0:
        notes.append("zero output variance: the metric does not vary over the design")
    rng = np.random.default_rng(seed)
    boot_s1 = np.full((n_boot, d), np.nan)
    boot_st = np.full((n_boot, d), np.nan)
    # resampling needs a positive variance and at least one resample.
    if variance > 0.0 and n_boot > 0:
        # each resample draws n rows with replacement and keeps the A, B and AB_i values of a row together.
        for k in range(n_boot):
            rows = rng.integers(0, n, n)
            boot_s1[k], boot_st[k], _ = _helper_saltelli_jansen(fA[rows], fB[rows], fAB[:, rows])
    # a percentile interval at level conf leaves (1 - conf) / 2 in each tail.
    lo_pct, hi_pct = (1.0 - conf) / 2.0 * 100.0, (1.0 + conf) / 2.0 * 100.0
    # A bootstrap column with no estimates has no percentile interval. Preserve NaN for its bounds.
    with _helper_missing_percentile_intervals():
        # without resamples the intervals are NaN.
        s1_ci = np.stack([np.nanpercentile(boot_s1, lo_pct, axis=0), np.nanpercentile(boot_s1, hi_pct, axis=0)],
                         axis=1) if n_boot else np.full((d, 2), np.nan)
        # the total-index interval uses the same percentiles and the same rule.
        st_ci = np.stack([np.nanpercentile(boot_st, lo_pct, axis=0), np.nanpercentile(boot_st, hi_pct, axis=0)],
                         axis=1) if n_boot else np.full((d, 2), np.nan)
    return SobolResult(names=names, s1=s1, st=st, s1_ci=s1_ci, st_ci=st_ci, variance=variance,
                       mean=float(np.mean(np.concatenate([fA, fB]))), n=n, n_boot=int(n_boot), conf=float(conf),
                       notes=notes)


# estimate first-order variance effects by binning independent input rows.
# X has shape (N, d) in uniform coordinates and y has shape (N,).
# `edges` can use hypothesis cumulative weights so each choice is a bin.
# otherwise use equal-probability bins.
# subtract estimated bin-mean sampling noise from the between-bin variance, then divide by total output variance.
# continuous effects within bins are lost, so smooth-input indices can be biased low.
# bootstrap intervals describe sampling uncertainty, not this bias.
# return indices (d,), intervals (d, 2), row count, and bin counts.
# axes - N = rows of X and y.
def helper_given_data_first_order(
    X: np.ndarray,  # X = X (1) - independent input rows in uniform coordinates, shape (N, d) - type float64 ndarray
    y: np.ndarray,  # y = y (metric unit) - finite model output of each row, shape (N,) - type float64 ndarray
    *,
    edges: Sequence[Sequence[float] | None] | None = None,  # edges = edges (1) - cumulative bin edges of each column ending at 1.0, or None for equal-probability bins - type sequence of float sequences or None
    n_bins: int = 8,  # n_bins = bins (1) - equal-probability bins of a column without edges - type int
    n_boot: int = 500,  # n_boot = resamples (1) - number of bootstrap resamples, 0 for no intervals - type int
    conf: float = 0.95,  # conf = level (1) - interval level, 0.95 for 95 percent - type float
    seed: int = 0,  # seed = seed (1) - bootstrap random seed - type int
) -> dict:  # return = estimates (1) - s1 of length d, s1_ci of shape (d, 2), row count n and bins per column n_bins - type dict
    X = np.asarray(X, float)
    y = np.asarray(y, float).ravel()
    N, d = X.shape
    # each row needs one finite output for the bin means.
    if y.size != N or not np.all(np.isfinite(y)):
        raise ValueError("given_data_first_order needs one finite y per row")
    bin_of_row = np.empty((N, d), dtype=np.int64)          # bin index of every row, per input column
    n_bins_of_col = []
    for i in range(d):
        # a column without edges uses equal-probability bins, and otherwise the hypothesis cumulative weights.
        col_edges = None if edges is None else edges[i]
        if col_edges is None:
            # the interior edges of n_bins equal-probability bins on [0, 1].
            inner = np.linspace(0.0, 1.0, n_bins + 1)[1:-1]
        else:
            inner = np.asarray(col_edges, float)[:-1]          # cdf without its final 1.0
        # searchsorted gives the bin of each row, and k interior edges make k + 1 bins.
        bin_of_row[:, i] = np.searchsorted(inner, X[:, i], side="right")
        n_bins_of_col.append(len(inner) + 1)

    s1 = _helper_estimate_binned_s1(np.arange(N), y, bin_of_row, n_bins_of_col, d)
    rng = np.random.default_rng(seed)
    # each bootstrap resample draws N rows with replacement, and no resamples give an empty set.
    boot = (np.array([_helper_estimate_binned_s1(rng.integers(0, N, N), y, bin_of_row, n_bins_of_col, d)
                      for _ in range(int(n_boot))]) if n_boot
            else np.full((0, d), np.nan))
    # a percentile interval at level conf leaves (1 - conf) / 2 in each tail.
    lo_pct, hi_pct = (1.0 - conf) / 2.0 * 100.0, (1.0 + conf) / 2.0 * 100.0
    # A bootstrap column with no estimates has no percentile interval. Preserve NaN for its bounds.
    with _helper_missing_percentile_intervals():
        # without resamples the intervals are NaN.
        ci = np.stack([np.nanpercentile(boot, lo_pct, axis=0), np.nanpercentile(boot, hi_pct, axis=0)], axis=1) \
            if n_boot else np.full((d, 2), np.nan)
    return {"s1": s1, "s1_ci": ci, "n": int(N), "n_bins": n_bins_of_col}


# first-order index of each column from the bin means of the selected rows.
# axes - N = rows of y and bin_of_row.
def _helper_estimate_binned_s1(
    rows: np.ndarray,  # rows = rows (1) - indices of the rows to use, with repeats in a bootstrap resample, length N - type int64 ndarray
    y: np.ndarray,  # y = y (metric unit) - finite model output of each row, shape (N,) - type float64 ndarray
    bin_of_row: np.ndarray,  # bin_of_row = bins (1) - bin index of every row, per input column, shape (N, d) - type int64 ndarray
    n_bins_of_col: Sequence[int],  # n_bins_of_col = bins (1) - number of bins of each input column, length d - type sequence of int
    d: int,  # d = d (1) - number of input dimensions - type int
) -> np.ndarray:  # return = s1 (1) - first-order index of each column, NaN when the output does not vary, shape (d,) - type float64 ndarray
    yy = y[rows]
    v = float(np.var(yy))
    out = np.full(d, np.nan)
    # a constant output has no variance to split, so every index is NaN.
    if not v > 0.0:
        return out
    m, n = float(np.mean(yy)), yy.size
    # estimate the index of each column from the bin means of the output.
    for i in range(d):
        b = bin_of_row[rows, i]
        # the count, output sum and output square sum of each bin give its mean and variance.
        cnt = np.bincount(b, minlength=n_bins_of_col[i]).astype(float)
        s = np.bincount(b, weights=yy, minlength=n_bins_of_col[i])
        s2 = np.bincount(b, weights=yy * yy, minlength=n_bins_of_col[i])
        # only occupied bins have a mean.
        k = cnt > 0
        mk = s[k] / cnt[k]
        # between-bin variance = sum over bins of count * (bin mean - mean)^2 / n.
        between = float(np.sum(cnt[k] * (mk - m) ** 2)) / n
        # subtract the estimated bin-mean sampling noise from the between-bin variance, then divide by the total output variance.
        var_k = np.where(cnt[k] > 1, (s2[k] - cnt[k] * mk ** 2) / np.maximum(cnt[k] - 1, 1), 0.0)
        out[i] = (between - float(np.sum(var_k)) / n) / v
    # the loop has filled the index of every column.
    return out


# ishigami test function of u in [0, 1]^3, with x = -pi + 2 pi u — sin x1 + a sin^2 x2 + b x3^4 sin x1.
def helper_ishigami(
    u: np.ndarray,  # u = u (1) - uniform inputs in [0, 1], three per row, shape (rows, 3) - type float64 ndarray
    a: float = 7.0,  # a = a (1) - coefficient of the sin^2 x2 term - type float
    b: float = 0.1,  # b = b (1) - coefficient of the x3^4 sin x1 term - type float
) -> np.ndarray:  # return = f (1) - Ishigami function value of each row, shape (rows,) - type float64 ndarray
    # x = -pi + 2 pi u maps each uniform input onto [-pi, pi].
    x = -math.pi + 2.0 * math.pi * np.asarray(u, float)
    # f = sin x1 + a sin^2 x2 + b x3^4 sin x1.
    return np.sin(x[:, 0]) + a * np.sin(x[:, 1]) ** 2 + b * x[:, 2] ** 4 * np.sin(x[:, 0])


# analytic first-order and total Sobol indices of `helper_ishigami` (uniform inputs on [-pi, pi]).
def helper_ishigami_indices(
    a: float = 7.0,  # a = a (1) - coefficient of the sin^2 x2 term - type float
    b: float = 0.1,  # b = b (1) - coefficient of the x3^4 sin x1 term - type float
) -> dict:  # return = indices (1) - analytic s1 and st arrays of length 3 and the output variance - type dict
    # v1, v2 and v13 are the partial variances of x1, x2 and the x1 x3 interaction, and v is the total variance.
    p4, p8 = math.pi ** 4, math.pi ** 8
    v1 = 0.5 * (1.0 + b * p4 / 5.0) ** 2
    v2 = a * a / 8.0
    v13 = 8.0 * b * b * p8 / 225.0
    v = a * a / 8.0 + b * p4 / 5.0 + b * b * p8 / 18.0 + 0.5
    return {"s1": np.array([v1 / v, v2 / v, 0.0]), "st": np.array([(v1 + v13) / v, v2 / v, v13 / v]),
            "variance": v}


# (S1 (d,), ST (d,), V) by the formulas of the module comments.
# a zero variance gives NaN indices.
def _helper_saltelli_jansen(
    fA: np.ndarray,  # fA = f_A (metric unit) - model values on the A rows, length n - type float64 ndarray
    fB: np.ndarray,  # fB = f_B (metric unit) - model values on the B rows, length n - type float64 ndarray
    fAB: np.ndarray,  # fAB = f_AB (metric unit) - model values on the AB_i rows, shape (d, n) - type float64 ndarray
) -> tuple[
    np.ndarray,  # return[0] = S1 (1) - first-order index of each input, shape (d,) - type float64 ndarray
    np.ndarray,  # return[1] = ST (1) - total index of each input, shape (d,) - type float64 ndarray
    float,  # return[2] = V (metric unit squared) - variance of the pooled A and B values - type float
]:
    # V = Var([f_A, f_B]) pools the A and B rows.
    variance = float(np.var(np.concatenate([fA, fB])))
    # a zero variance leaves the normalized indices undefined.
    if not variance > 0.0:
        d = fAB.shape[0]
        # NaN marks the undefined indices, and the zero variance lets the caller add its note.
        return (
            np.full(d, np.nan),
            np.full(d, np.nan),
            variance,
        )
    # S_i = mean(f_B (f_AB_i - f_A)) / V, the Saltelli (2010) first-order estimator.
    s1 = np.mean(fB[None, :] * (fAB - fA[None, :]), axis=1) / variance
    # ST_i = mean((f_A - f_AB_i)^2) / (2 V), the Jansen (1999) total estimator.
    st = 0.5 * np.mean((fA[None, :] - fAB) ** 2, axis=1) / variance
    return (
        s1,
        st,
        variance,
    )


# Preserve missing confidence intervals when all bootstrap samples for an input are NaN.
@contextlib.contextmanager
def _helper_missing_percentile_intervals() -> Iterator[None]:  # return = context (1) - reports NaN bounds for an input with no usable bootstrap sample - type Iterator[None]
    # NumPy already returns NaN in this case. Suppress its repeated notice for that column only.
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=r"^All-NaN slice encountered$", category=RuntimeWarning)
        yield


# the uncertainty set as u-columns
# one `uncertainty` entry as an axis of u in [0, 1] (the map that realize applies in lhs mode).
# `kind` is "hypothesis", "interval" or "dist".
# `target` is the entry's `target` field — the config path it sets, or None (for example a hypothesis whose choices name their own paths).
# `pinned` is the pinned value or choice ("follows <leader>" for a label entry, which realize sets from its leader), None when realize draws the entry.
# `fields` are the entry's fields as in the preset.
@dataclass
class EntryAxis:
    name: str
    kind: str
    target: str | None
    pinned: Any
    fields: dict
    choices: tuple = ()            # hypothesis - every choice, in realize's order
    weights: tuple = ()            # hypothesis - normalized weights (0 outside the allowed set)
    cdf: tuple = ()                # hypothesis - cumulative weights (the u bin edges of the choices)
    nominal: Any = None            # hypothesis - choice name - interval/dist - value (config units) or None

    # the hypothesis choices that the sampled set can reach (positive weight).
    @property
    def helper_support(
        self: EntryAxis,  # self = axis (1) - one uncertainty entry as an axis of u - type EntryAxis
    ) -> tuple:  # return = choices (1) - hypothesis choices with positive weight, in realize's order - type tuple
        # zero-weight choices are stress corners that the sampled set cannot reach.
        return tuple(c for c, w in zip(self.choices, self.weights) if w > 0)

    # the draw realize makes from u — a choice name, or a value in config units.
    def helper_value_of_u(
        self: EntryAxis,  # self = axis (1) - one uncertainty entry as an axis of u - type EntryAxis
        u: float,  # u = u (1) - uniform coordinate in [0, 1] - type float
    ) -> Any:  # return = draw (config units) - choice name for a hypothesis, else a value in config units - type str or float
        # clip u by LHS_CLIP at both ends, as in the map that realize applies in lhs mode.
        u = float(np.clip(u, LHS_CLIP, 1.0 - LHS_CLIP))
        if self.kind == "hypothesis":
            # the cumulative weights are the u bin edges, and min keeps u at the top edge in the last choice.
            idx = min(int(np.searchsorted(np.asarray(self.cdf), u, side="right")), len(self.choices) - 1)
            # a hypothesis draw is the name of the choice whose bin holds u.
            return self.choices[idx]
        return float(helper_uncertainty_quantile(self.fields, self.kind, np.array([u]))[0])

    # a u that realize maps to `value` — the middle of the choice's bin, or the inverse CDF of a number.
    def helper_u_of_value(
        self: EntryAxis,  # self = axis (1) - one uncertainty entry as an axis of u - type EntryAxis
        value: Any,  # value = value (config units) - choice name for a hypothesis, else a number in config units - type Any
    ) -> float:  # return = u (1) - uniform coordinate that realize maps to value - type float
        if self.kind == "hypothesis":
            # a hypothesis value is a choice name.
            choice = str(value)
            # a name outside the choices has no bin.
            if choice not in self.choices:
                raise ValueError(f"uncertainty.{self.name}: {choice!r} is not a choice of {self.choices}")
            i = self.choices.index(choice)
            # a zero-weight choice is a stress corner that the sampled set cannot reach.
            if self.weights[i] <= 0:
                raise ValueError(f"uncertainty.{self.name}: choice {choice!r} has zero weight (a stress corner); "
                                 "the sampled set cannot reach it")
            # the bin of choice i starts at the previous cumulative weight, or at 0 for the first choice.
            lo = self.cdf[i - 1] if i > 0 else 0.0
            # the middle of the bin, (lo + hi) / 2, maps back to the choice.
            return 0.5 * (lo + self.cdf[i])
        return float(helper_uncertainty_rank(self.fields, self.kind, float(value)))

    # (label, u) of the one-at-a-time points — u = 0 and 1 (the ends) for an interval.
    # u = 0.025 and 0.975 for a dist entry, truncated or not.
    # every reachable choice other than the nominal for a hypothesis.
    def helper_tornado_points(
        self: EntryAxis,  # self = axis (1) - one uncertainty entry as an axis of u - type EntryAxis
    ) -> list[tuple[str, float]]:  # return = points (1) - label and u of each one-at-a-time point - type list[tuple[str, float]]
        # a hypothesis moves to every reachable choice other than the nominal.
        if self.kind == "hypothesis":
            return [(c, self.helper_u_of_value(c)) for c in self.helper_support if c != self.nominal]
        # an interval moves to both ends of its range.
        if self.kind == "interval":
            return [("low", 0.0), ("high", 1.0)]
        # a dist entry moves to its 2.5 and 97.5 percent quantiles.
        return [("p2.5", 0.025), ("p97.5", 0.975)]


# the `uncertainty` entries of a Config as the u-columns of realize's Latin hypercube.
# Column i of a u matrix belongs to `names[i]` (the entry names, sorted, as in realize).
# `axes` maps each name to its `EntryAxis`.
# the property `helper_d` is the number of columns (D in the comments).
class UncertaintySpace:

    # map each uncertainty entry of the configuration to its axis of u.
    def __init__(
        self: UncertaintySpace,  # self = space (1) - uncertainty set being built - type UncertaintySpace
        cfg: Config,  # cfg = config (declared units) - loaded configuration with its uncertainty entries - type Config
    ) -> None:  # return = None - names and axes are filled in place - type None
        from mrm.params.config import _assembly_hypothesis_choices
        self.cfg = cfg
        self.names: list[str] = sorted(cfg.uncertainty)
        self.axes: dict[str, EntryAxis] = {}
        # build the axis of each entry in column order.
        for name in self.names:
            entry = cfg.uncertainty[name]
            fields = dict(entry.fields)
            if entry.fields.get("kind") == "hypothesis":
                # a hypothesis axis divides u into bins of its allowed choices by weight.
                choices = tuple(_assembly_hypothesis_choices(entry))
                allowed = entry.restrict or list(choices)
                weight_of = {str(k): v for k, v in (fields.get("weights") or {}).items()}
                # a choice outside restrict gets zero weight, and an allowed choice without a listed weight gets 1.
                weights = np.array([float(weight_of.get(c, 1.0)) if c in allowed else 0.0 for c in choices])
                # at least one allowed choice needs positive weight to be drawn.
                if weights.sum() <= 0:
                    raise ValueError(f"uncertainty.{name}: weights sum to zero")
                # normalize the weights so that their cumulative sum ends at 1.
                weights = weights / weights.sum()
                nominal = str(fields.get("nominal"))
                # a restriction excluding the nominal label makes the first permitted label the nominal choice.
                nominal = nominal if nominal in allowed else allowed[0]
                # a label entry (follows - + map:) is not drawn - realize sets it from its leader.
                # so it is not an axis of u - the leader's axis carries the joint hypothesis.
                pinned = entry.pinned if entry.helper_leader_name is None else (entry.pinned or f"follows {entry.helper_leader_name}")
                self.axes[name] = EntryAxis(name, "hypothesis", entry.fields.get("target"), pinned, fields, choices,
                                            tuple(weights), tuple(np.cumsum(weights)), nominal)
            else:
                # every entry other than a hypothesis is an interval or a distribution.
                kind = "interval" if entry.fields.get("kind") == "interval" else "dist"
                self.axes[name] = EntryAxis(name, kind, entry.fields.get("target"), entry.pinned, fields,
                                            nominal=self._helper_numeric_nominal(entry))

    # nominal value of an interval or dist entry (config units) — its `nominal` field.
    # else None for an entry without a target.
    # else 1 (mode scale), 0 (mode offset), or, for mode absolute, the target leaf's value when all its elements are equal.
    # else None.
    def _helper_numeric_nominal(
        self: UncertaintySpace,  # self = space (1) - uncertainty set whose configuration supplies leaf values - type UncertaintySpace
        entry: UncertaintyEntry,  # entry = entry (declared units) - one interval or dist uncertainty entry - type UncertaintyEntry
    ) -> float | None:  # return = nominal (config units) - nominal value of the entry, or None when it has none - type float or None
        nominal = entry.fields.get("nominal")
        # an explicit nominal field is the nominal value.
        if isinstance(nominal, (int, float)):
            return float(nominal)
        # an entry without a target sets no config value, so it has no nominal.
        if entry.fields.get("target") is None:
            return None
        mode = entry.fields.get("mode", "absolute")
        # multiplying by one leaves the target leaf intact, so a scale entry is nominal at 1.
        if mode == "scale":
            return 1.0
        # adding zero leaves the target leaf intact, so an offset entry is nominal at 0.
        if mode == "offset":
            return 0.0
        values = np.asarray(self.cfg.helper_device_value(entry.fields.get("target")), float).ravel()   # absolute without a nominal - the leaf keeps it
        # an absolute entry keeps the leaf, whose value is a nominal only when all its elements are equal.
        if values.size and np.allclose(values, values[0], rtol=0, atol=0):
            return float(values[0])
        return None

    # number of entries (columns of a u matrix).
    @property
    def helper_d(
        self: UncertaintySpace,  # self = space (1) - uncertainty set as the columns of u - type UncertaintySpace
    ) -> int:  # return = D (columns) - number of uncertainty entries - type int
        # each named entry is one column of a u matrix.
        return len(self.names)

    # the entries that realize draws (not pinned).
    @property
    def helper_free(
        self: UncertaintySpace,  # self = space (1) - uncertainty set as the columns of u - type UncertaintySpace
    ) -> list[str]:  # return = names (1) - entries that realize draws, in column order - type list[str]
        return [n for n in self.names if self.axes[n].pinned is None]

    # (D,) u of the nominal world.
    # a pinned entry gets 0.5 (realize ignores it).
    # raises for a drawn entry without a nominal that a u can express.
    def helper_nominal_u(
        self: UncertaintySpace,  # self = space (1) - uncertainty set as the columns of u - type UncertaintySpace
    ) -> np.ndarray:  # return = u (1) - u of the nominal world, length D - type float64 ndarray
        uniforms = np.full(self.helper_d, 0.5)
        # fill the drawn columns with the u of their nominal values.
        for i, n in enumerate(self.names):
            axis = self.axes[n]
            # realize ignores a pinned entry, so its column keeps 0.5.
            if axis.pinned is not None:
                continue
            # a drawn entry needs a nominal that some u can express.
            if axis.nominal is None:
                raise ValueError(f"uncertainty.{n} has no nominal value a u can express")
            uniforms[i] = axis.helper_u_of_value(axis.nominal)
        return uniforms

    # (B, D) u matrix — `base` (D,) in every row, then the given columns ({name — (B,)}) replaced.
    # axes - B = rows of the design, D = uncertainty entries.
    def helper_design(
        self: UncertaintySpace,  # self = space (1) - uncertainty set as the columns of u - type UncertaintySpace
        base: np.ndarray,  # base = u (1) - base row of u, length D - type float64 ndarray
        columns: Mapping[str, np.ndarray],  # columns = columns (1) - replacement column of each named entry, each of length B - type Mapping[str, np.ndarray]
    ) -> np.ndarray:  # return = U (1) - u matrix with base in every row and the given columns replaced, shape (B, D) - type float64 ndarray
        sizes = {np.asarray(v).size for v in columns.values()} or {1}
        # all replaced columns must give the same number of rows.
        if len(sizes) != 1:
            raise ValueError("every column must have the same length")
        n_rows = sizes.pop()
        U = np.tile(np.asarray(base, float)[None, :], (n_rows, 1))
        # each named column replaces the base value in every row.
        for n, col in columns.items():
            U[:, self.names.index(n)] = np.asarray(col, float).ravel()
        return U

    # {name — [draw per row]} that realize should produce from `U` (choice names or values).
    # axes - B = rows of the design, D = uncertainty entries.
    def helper_expected_world(
        self: UncertaintySpace,  # self = space (1) - uncertainty set as the columns of u - type UncertaintySpace
        U: np.ndarray,  # U = U (1) - u matrix, shape (B, D) - type float64 ndarray
    ) -> dict[str, list]:  # return = draws (config units) - draw of each row for each drawn entry - type dict[str, list]
        return {n: [self.axes[n].helper_value_of_u(u) for u in U[:, i]] for i, n in enumerate(self.names)
                if self.axes[n].pinned is None}

    # readable value of entry `name` at u — a choice name, or a number with 4 significant digits.
    def helper_describe(
        self: UncertaintySpace,  # self = space (1) - uncertainty set as the columns of u - type UncertaintySpace
        name: str,  # name = entry (1) - uncertainty entry name - type str
        u: float,  # u = u (1) - uniform coordinate in [0, 1] - type float
    ) -> str:  # return = text (1) - choice name, or the value with 4 significant digits - type str
        v = self.axes[name].helper_value_of_u(u)
        # a hypothesis draw is already a name, and a number is printed with 4 significant digits.
        return v if isinstance(v, str) else f"{v:.4g}"


# realize `space.cfg` with `U` injected and compare each world's draws with the intended values.
# returns {"ok" — bool, "mismatches" — [str] (the first 20), "n_mismatches" — int, "worlds" — B}.
# it reads `PlantParams.world`, which holds a hypothesis as a choice index and an interval as a value.
# axes - B = worlds, D = uncertainty entries.
def validation_check_injection(
    space: UncertaintySpace,  # space = space (1) - uncertainty set whose configuration is realized - type UncertaintySpace
    U: np.ndarray,  # U = U (1) - injected u matrix, shape (B, D) - type float64 ndarray
    *,
    rtol: float = 1e-9,  # rtol = rtol (1) - relative tolerance for numeric draws - type float
) -> dict:  # return = report (1) - ok flag, first 20 mismatches, mismatch count and world count - type dict
    from mrm import params
    # Use the chosen rows for the draws so we can compare the realized inputs to the intended world one by one.
    with assembly_use_world_design(U):
        plant = params.assembly_device_worlds(space.cfg, U.shape[0], seeds=0, uncertainty="lhs", variation="off")
    expected = space.helper_expected_world(U)
    mismatches = []
    # compare each drawn entry with its intended values, world by world.
    for n, values in expected.items():
        draws = np.asarray(plant.world[n])
        axis = space.axes[n]
        # each world b must reproduce its intended draw.
        for b, v in enumerate(values):
            # PlantParams.world holds a hypothesis as a choice index.
            if axis.kind == "hypothesis":
                drawn = plant.world_choices[n][int(draws[b])]
                # a different choice name is a mismatch.
                if drawn != v:
                    mismatches.append(f"{n}[{b}]: realize drew {drawn}, intended {v}")
            # an interval or dist draw is a value compared within rtol.
            elif not np.isclose(float(draws[b]), float(v), rtol=rtol, atol=0.0):
                mismatches.append(f"{n}[{b}]: realize drew {float(draws[b])!r}, intended {v!r}")
    return {"ok": not mismatches, "mismatches": mismatches[:20], "n_mismatches": len(mismatches),
        "worlds": int(U.shape[0])}


# tornado (one entry at a time)
# one-at-a-time swings of each metric.
# `points` — (entry, label, {metric — value}) for every tornado world.
# `base` — {metric — value in the nominal world}.
# returns {metric — [{entry, lo, hi, lo_label, hi_label, swing, values, labels}]}, sorted by swing, largest first.
# lo and hi are the smallest and largest values over the entry's points and the base, so the base is always inside the bar.
# a non-finite value is kept (its label, for example `inf`) and makes the swing infinite.
# an entry
# whose values are all NaN (the metric is undefined at each of its points) keeps lo = hi = swing = NaN.
def helper_tornado_table(
    base: Mapping[str, float],  # base = base (metric units) - value of each metric in the nominal world - type Mapping[str, float]
    points: Sequence[tuple[str, str, Mapping[str, float]]],  # points = points (metric units) - entry, label and metric values of every tornado world - type Sequence[tuple[str, str, Mapping[str, float]]]
    metrics: Sequence[str],  # metrics = metrics (1) - metric names to tabulate - type Sequence[str]
) -> dict[str, list[dict]]:  # return = table (metric units) - for each metric, one bar per entry sorted by swing - type dict[str, list[dict]]
    out: dict[str, list[dict]] = {}
    # build the bars of each metric separately.
    for metric in metrics:
        rows: dict[str, dict] = {}
        # group the tornado worlds by entry.
        for entry, label, vals in points:
            v = float(vals.get(metric, np.nan))
            r = rows.setdefault(entry, {"entry": entry, "values": [], "labels": []})
            r["values"].append(v)
            r["labels"].append(label)
        nominal = float(base.get(metric, np.nan))
        metric_rows = []
        # one bar per entry spans its smallest and largest values.
        for entry, r in rows.items():
            values = np.asarray(r["values"], float)
            labels = list(r["labels"])
            # NaN values are ignored when locating the smallest value, and an all-NaN entry uses its first point.
            i_lo = int(np.nanargmin(np.where(np.isnan(values), np.inf, values))) if np.any(~np.isnan(values)) else 0
            # the same rule locates the largest value.
            i_hi = int(np.nanargmax(np.where(np.isnan(values), -np.inf, values))) if np.any(~np.isnan(values)) else 0
            lo, hi = float(values[i_lo]), float(values[i_hi])
            lo_label, hi_label = labels[i_lo], labels[i_hi]
            # widen the bar to the base - an all-NaN entry (lo = hi = NaN) stays NaN
            if np.isfinite(nominal) and lo > nominal:
                lo, lo_label = nominal, "nominal"
            # a base above the largest value moves the top of the bar to the nominal.
            if np.isfinite(nominal) and hi < nominal:
                hi, hi_label = nominal, "nominal"
            # a non-finite value is kept in the bar, so an invalid inf - inf difference is not reported as a warning.
            with np.errstate(invalid="ignore"):
                # swing = hi - lo, and an all-NaN entry keeps a NaN swing.
                swing = hi - lo if not (np.isnan(lo) or np.isnan(hi)) else np.nan
            metric_rows.append({"entry": entry, "lo": lo, "hi": hi, "lo_label": lo_label, "hi_label": hi_label,
                        "swing": float(swing), "values": [float(x) for x in values], "labels": labels})
        metric_rows.sort(key=_helper_tornado_sort_key)
        out[metric] = metric_rows
    return out


# sort key of one tornado bar.
def _helper_tornado_sort_key(
    r: Mapping,  # r = bar (metric units) - one helper_tornado_table bar with its swing and entry name - type Mapping
) -> tuple:  # return = key (1) - negated ranking swing and entry name - type tuple
    # largest swing first - +inf before every finite swing, NaN last - ties by entry name
    return (-(r["swing"] if np.isfinite(r["swing"]) else (np.inf if r["swing"] > 0 else -1)),
            r["entry"])


# the k entries with the largest normalized swing.
# Per metric, the normalized swing is swing / (largest finite swing of that metric).
# an infinite swing counts as 1.
# the score of an entry is its largest normalized swing over the metrics (ties by name).
def helper_screen_top(
    tornado: Mapping[str, Sequence[Mapping]],  # tornado = tornado (metric units) - helper_tornado_table output with the bars of each metric - type Mapping[str, Sequence[Mapping]]
    k: int = 8,  # k = k (1) - number of entries to keep - type int
) -> list[str]:  # return = names (1) - the k entries with the largest score, ties by name - type list[str]
    score: dict[str, float] = {}
    # score each entry by its largest normalized swing over the metrics.
    for m, rows in tornado.items():
        finite_swings = [r["swing"] for r in rows if np.isfinite(r["swing"]) and r["swing"] > 0]
        # the largest positive finite swing normalizes the metric, and without one every finite swing scores 0.
        ref = max(finite_swings) if finite_swings else 0.0
        # each bar contributes its normalized swing to the score of its entry.
        for r in rows:
            s = r["swing"]
            # normalized swing = swing / ref, an infinite swing counts as 1, and an undefined one counts as 0.
            x = 1.0 if (np.isinf(s) and s > 0) else (s / ref if ref > 0 and np.isfinite(s) else 0.0)
            score[r["entry"]] = max(score.get(r["entry"], 0.0), x)
    return [e for e, _ in sorted(score.items(), key=_helper_screen_sort_key)[:k]]


# sort key of one scored entry.
def _helper_screen_sort_key(
    t: tuple[str, float],  # t = item (1) - entry name and its score - type tuple[str, float]
) -> tuple:  # return = key (1) - negated score and entry name - type tuple
    # largest score first, ties by entry name.
    return (
        -t[1],
        t[0],
    )


# identifiability
# sVD of a normalized Jacobian and the linearized half-prior rule.
# `J` (n_residuals, n_params) — d(residual / sigma) / d(parameter / prior half-width).
# Rows with a non-finite entry are dropped.
# a singular value at or below `rcond` times the largest is a null direction.
# returns —
# `s` — singular values, descending.
# `condition` — s_max / s_min (inf when singular).
# `rank`.
# `directions` — [{s, identified (s >= `HALF_PRIOR_SINGULAR_VALUE`), loadings — the `top` (name, v) with the largest |v| first}].
# Per parameter — `half_width_95` = 1.96 sqrt((J^T J)^+_jj), inf when the parameter loads on a null direction.
# `interval_frac_of_prior` = 95 % interval width / prior width (equal to half_width_95, because the prior half-width is 1).
# `half_prior_rule` (the interval is at most half the prior range).
# and `column_norm` (the sensitivity of each parameter alone).
def validation_identifiability(
    J: np.ndarray,  # J = J (1) - d(residual / sigma) / d(parameter / prior half-width), shape (n_residuals, n_params) - type float64 ndarray
    names: Sequence[str],  # names = names (1) - parameter name of each column - type Sequence[str]
    *,
    rcond: float = 1e-10,  # rcond = rcond (1) - relative singular value at or below which a direction is null - type float
    top: int = 4,  # top = top (1) - number of loadings listed per direction - type int
) -> dict:  # return = summary (1) - singular values, condition, rank, directions and per-parameter half-widths - type dict
    J = np.asarray(J, float)
    names = list(names)
    # J needs one named column per parameter.
    if J.ndim != 2 or J.shape[1] != len(names):
        raise ValueError("J must be (n_residuals, n_params) with one name per column")
    # rows with a non-finite entry are dropped.
    good_rows = np.all(np.isfinite(J), axis=1)
    J_good = J[good_rows]
    # an empty Jacobian has no singular values and no directions.
    _, s, Vt = (np.linalg.svd(J_good, full_matrices=False) if J_good.size
                else (None, np.zeros(0), np.zeros((0, J.shape[1]))))
    # pad the singular values with zeros up to one per parameter.
    n_params = J.shape[1]
    s_full = np.zeros(n_params)
    s_full[:s.size] = s
    if s.size < n_params:                                # fewer residuals than parameters - extra null directions
        _, _, Vt_full = np.linalg.svd(np.vstack([J_good, np.zeros((n_params - J_good.shape[0], n_params))]),
                                      full_matrices=True)
        Vt = Vt_full
    # an empty Jacobian has largest singular value 0.
    s_max = float(s_full.max()) if s_full.size else 0.0
    # a singular value at or below rcond times the largest is a null direction.
    null_directions = s_full <= rcond * max(s_max, 1e-300)
    # (J^T J)^+ = V diag(1 / s^2) V^T, with the null directions dropped.
    inv_s2 = np.where(null_directions, 0.0, 1.0 / np.where(null_directions, 1.0, s_full) ** 2)
    covariance = (Vt.T * inv_s2[None, :]) @ Vt                  # pseudo-inverse of J^T J
    # half_width_95 = 1.96 sqrt((J^T J)^+_jj) for each parameter, in prior half-widths.
    half_width = _Z_95 * np.sqrt(np.maximum(np.diag(covariance), 0.0))
    # a parameter that loads on a null direction has an infinite half-width.
    if null_directions.any():
        # the largest |loading| of each parameter over the null directions.
        null_loading = np.max(np.abs(Vt[null_directions, :]), axis=0)
        half_width = np.where(null_loading > 1e-6, np.inf, half_width)
    directions = []
    for k in range(n_params):
        # direction k is row k of V^T, and its loadings are listed largest |v| first.
        v = Vt[k]
        order = np.argsort(-np.abs(v))[:top]
        directions.append({"s": float(s_full[k]), "identified": bool(s_full[k] >= HALF_PRIOR_SINGULAR_VALUE),
                           "loadings": [(names[j], float(v[j])) for j in order]})
    with np.errstate(divide="ignore"):
        # condition = s_max / s_min, infinite when the smallest singular value is zero.
        condition = float(s_max / s_full.min()) if s_full.size and s_full.min() > 0 else float("inf")
    # the half-prior rule holds when the 95 percent interval is at most half the prior range, that is half_width_95 <= 0.5.
    return {"names": names, "s": [float(x) for x in s_full], "condition": condition,
            "rank": int(np.sum(~null_directions)), "n_residuals_used": int(good_rows.sum()),
            "n_residuals_dropped": int((~good_rows).sum()), "directions": directions,
            "half_width_95": [float(x) for x in half_width], "interval_frac_of_prior": [float(x) for x in half_width],
            "half_prior_rule": [bool(x <= 0.5) for x in half_width],
            "column_norm": [float(x) for x in np.linalg.norm(np.where(np.isfinite(J), J, 0.0), axis=0)],
            "threshold_singular_value": HALF_PRIOR_SINGULAR_VALUE}
