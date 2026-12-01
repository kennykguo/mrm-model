# Describe the scoring reference and allocate accumulators for the requested worlds.
from __future__ import annotations

from mrm.core.device_inputs import helper_design_getter

import math
from dataclasses import dataclass
from typing import Any, Mapping

import numpy as np

from mrm.sim.scoring.accumulate import (
    metrics_reset_row,
)
from mrm.sim.scoring.fields import (
    AI_PREV_POP_REG,
    AI_PREV_POP_TICK,
    MP_ABOVE0,
    MP_BER_LIMIT,
    MP_COARSE_BIN,
    MP_COARSE_W,
    MP_DT,
    MP_FINE_BIN,
    MP_FINE_W,
    MP_HYST,
    MP_THR,
    MPI_BER_WIN,
    MPI_CODE_HI,
    MPI_CODE_LO,
    MPI_HIST,
    MPI_N_ABOVE,
    MPI_NCOARSE,
    MPI_NFINE,
    N_ABOVE_MAX,
    N_RUNHIST,
    NAF,
    NAI,
    NMP_F,
    NMP_I,
)

# settings and state
# references of the lock error (module comments)
LOCK_REFERENCES = ("line", "oracle", "target")


# lock references, acceptance thresholds, and optional metric settings.
# lock error is detuning minus reference.
# line uses zero.
# oracle follows the best stable relOMA point, reevaluated periodically.
# target uses the supplied lock_target_pm array.
# oracle mode needs oracle evaluation enabled.
# a fringe lock needs oracle or target reference to make a narrow error budget meaningful.
# lock_threshold_pm and hysteresis_pm set lock detection.
# first entry uses the threshold.
# reentry uses threshold minus hysteresis.
# exit uses the threshold.
# the default 5 pm budget comes from the textbook and is not independently verified.
# time_above_pm counts error above each threshold without hysteresis.
# ber_sample_period_s sets complete BER windows and ber_limit their acceptance limit.
# defaults are 2 s and 1e-9.
# relOMA means through-port OMA divided by ring input power.
# wrong_line_window_fwhm and allowed_assignments set wrong-line rules.
# optional histograms use 0.1 pm fine bins and 10 pm coarse bins by default.
# oracle_points samples plus or minus 1.5 linewidths.
# oracle_period_ticks defaults to 1000.
# these options set reporting and oracle resolution, not controller gains.
@dataclass
class MetricsSpec:
    lock_threshold_pm: float = 5.0
    hysteresis_pm: float = 1.0
    ber_sample_period_s: float = 2.0
    reloma_definition: str = "oma_over_pin"
    allowed_assignments: str = "fixed"
    time_above_pm: tuple = ()
    histogram: bool = True
    fine_bin_pm: float = 0.1
    coarse_bin_pm: float = 10.0
    wrong_line_window_fwhm: float = 1.0
    ber_limit: float = 1e-9
    oracle_period_ticks: int = 1000
    oracle_points: int = 151
    oracle: bool = True
    lock_reference: str = "line"
    lock_target_pm: Any = None

    def __post_init__(self):
        if self.reloma_definition != "oma_over_pin":
            raise ValueError("metrics.reloma_definition: only oma_over_pin (relOMA = OMA / P_in) is defined")
        if self.allowed_assignments not in ("fixed", "cyclic", "any"):
            raise ValueError("metrics.allowed_assignments must be fixed, cyclic or any")
        if not (self.lock_threshold_pm > 0 and 0 <= self.hysteresis_pm < self.lock_threshold_pm):
            raise ValueError("need lock_threshold_pm > 0 and 0 <= hysteresis_pm < lock_threshold_pm")
        if self.lock_reference not in LOCK_REFERENCES:
            raise ValueError(f"metrics.lock_reference must be one of {LOCK_REFERENCES}")
        if self.lock_reference == "oracle" and not self.oracle:
            raise ValueError("lock_reference='oracle' needs the oracle (oracle=True)")
        if self.lock_reference == "target" and self.lock_target_pm is None:
            raise ValueError("lock_reference='target' needs lock_target_pm (pm, scalar or (B, N))")
        thresholds = tuple(float(x) for x in (self.time_above_pm or (self.lock_threshold_pm,)))
        if len(thresholds) > N_ABOVE_MAX:
            raise ValueError(f"at most {N_ABOVE_MAX} time_above thresholds")
        object.__setattr__(self, "time_above_pm", thresholds)

    # 0 — a fixed reference (line or target, from MetricsState.ref). 1 — the oracle's operating point.
    @property
    def lock_reference_mode(self) -> int:
        return 1 if self.lock_reference == "oracle" else 0

    # the fixed lock reference (B, N) in m — zeros for 'line' and 'oracle' (the kernel fills the oracle's), lock_target_pm for 'target'.
    def reference_m(self, batch: int, n_rings: int) -> np.ndarray:
        if self.lock_reference != "target":
            return np.zeros((batch, n_rings))
        return np.ascontiguousarray(np.broadcast_to(np.asarray(self.lock_target_pm, float) * 1e-12,
                                                    (batch, n_rings)), dtype=np.float64).copy()

    # read metrics.* from a Config (or a mapping).
    # keyword arguments override.
    @classmethod
    def from_config(cls, cfg, **overrides) -> "MetricsSpec":
        def val(key, default):
            try:
                v = helper_design_getter(cfg)(key, None) if helper_design_getter(cfg) is not None else None
            except Exception:              # noqa: BLE001 - a Config raises for unknown keys in some modes
                v = None
            if isinstance(v, Mapping) and "value" in v:
                v = v["value"]
            return default if v is None else v
        settings = dict(lock_threshold_pm=float(val("metrics.lock_threshold_pm", 5.0)),
                  hysteresis_pm=float(val("metrics.hysteresis_pm", 1.0)),
                  ber_sample_period_s=float(val("metrics.ber_sample_period_s", 2.0)),
                  reloma_definition=str(val("metrics.reloma_definition", "oma_over_pin")),
                  allowed_assignments=str(val("metrics.allowed_assignments", "fixed")),
                  lock_reference=str(val("metrics.lock_reference", "line")),
                  lock_target_pm=val("metrics.lock_target_pm", None))
        settings.update(overrides)
        return cls(**settings)

    # allowed_assignments as the kernel's code — 0 fixed, 1 cyclic, 2 any.
    @property
    def assignment_mode(self) -> int:
        return ("fixed", "cyclic", "any").index(self.allowed_assignments)


# settings and metric accumulators for B worlds and N rings.
# mpf and mpi are packed float/integer settings.
# af and ai have shapes `(B, N, NAF)` and `(B, N, NAI)`.
# hist counts detuning ticks per bin.
# runhist counts excursions in log2 duration bins.
# ref holds the lock reference in m and can be updated by the oracle.
@dataclass
class MetricsState:
    spec: MetricsSpec
    mpf: np.ndarray
    mpi: np.ndarray
    af: np.ndarray
    ai: np.ndarray
    hist: np.ndarray
    runhist: np.ndarray
    dt_s: float
    hist_edges_m: np.ndarray | None = None
    ref: np.ndarray | None = None            # (B, N) lock reference detuning (m) - the kernel updates it ('oracle')

    # allocate settings, accumulators, and a common detuning histogram layout.
    # use the bank's largest linewidth for the fine region and half its largest FSR for the coarse tails.
    # add underflow and overflow bins.
    # reject a histogram buffer above 1 GiB.
    # code_lo and code_hi define the reported heater rails.
    @classmethod
    def build(cls, spec: MetricsSpec, batch: int, n_rings: int, dt_s: float, *, fwhm_max_m: float,
              fsr_max_m: float, code_lo: int, code_hi: int, histogram: bool | None = None) -> "MetricsState":
        hist_on = spec.histogram if histogram is None else bool(histogram)
        mpf = np.zeros(NMP_F)
        mpi = np.zeros(NMP_I, np.int64)
        mpf[MP_DT] = dt_s
        mpf[MP_THR] = spec.lock_threshold_pm * 1e-12
        mpf[MP_HYST] = spec.hysteresis_pm * 1e-12
        mpf[MP_BER_LIMIT] = spec.ber_limit
        fine_bin = spec.fine_bin_pm * 1e-12
        coarse_bin = spec.coarse_bin_pm * 1e-12
        fine_half_width = math.ceil(2.0 * fwhm_max_m / fine_bin) * fine_bin
        coarse_half_width = max(0.5 * fsr_max_m, fine_half_width + coarse_bin)
        fine_bins = int(round(2.0 * fine_half_width / fine_bin))
        coarse_bins = int(math.ceil((coarse_half_width - fine_half_width) / coarse_bin))
        mpf[MP_FINE_W] = fine_half_width
        mpf[MP_FINE_BIN] = fine_bin
        mpf[MP_COARSE_W] = fine_half_width + coarse_bins * coarse_bin
        mpf[MP_COARSE_BIN] = coarse_bin
        for i, t in enumerate(spec.time_above_pm):
            mpf[MP_ABOVE0 + i] = t * 1e-12
        mpi[MPI_HIST] = int(hist_on)
        mpi[MPI_NFINE] = fine_bins
        mpi[MPI_NCOARSE] = coarse_bins
        ber_window_ticks = spec.ber_sample_period_s / dt_s
        mpi[MPI_BER_WIN] = int(round(ber_window_ticks)) if spec.ber_sample_period_s > 0 else 0
        mpi[MPI_N_ABOVE] = len(spec.time_above_pm)
        mpi[MPI_CODE_LO] = int(code_lo)
        mpi[MPI_CODE_HI] = int(code_hi)
        histogram_bins = (fine_bins + 2 * coarse_bins + 2) if hist_on else 1
        buffer_bytes = batch * n_rings * histogram_bins * 8
        if hist_on and buffer_bytes > 1024 ** 3:
            raise MemoryError(f"detuning histogram needs {buffer_bytes / 1e9:.1f} GB; pass histogram=False")
        edges = None
        if hist_on:
            left = -fine_half_width - coarse_bin * np.arange(coarse_bins, 0, -1)
            fine = -fine_half_width + fine_bin * np.arange(fine_bins + 1)
            right = fine_half_width + coarse_bin * np.arange(1, coarse_bins + 1)
            edges = np.concatenate([[-np.inf], left, fine, right, [np.inf]])
        return cls(spec=spec, mpf=mpf, mpi=mpi, af=np.zeros((batch, n_rings, NAF)),
                   ai=np.zeros((batch, n_rings, NAI), np.int64), hist=np.zeros((batch, n_rings, histogram_bins),
                       np.int64),
                   runhist=np.zeros((batch, n_rings, N_RUNHIST), np.int64), dt_s=float(dt_s), hist_edges_m=edges,
                   ref=spec.reference_m(batch, n_rings))

    # clear every world's accumulators at the reset tick k0.
    # reg (B, N) — the initial heater registers.
    def reset(self, k0: int, reg) -> None:
        reg = np.asarray(reg, np.int64)
        if self.ref is not None:
            self.ref[...] = self.spec.reference_m(*self.ref.shape)
        for b in range(self.af.shape[0]):
            metrics_reset_row(np.int64(k0), reg[b], self.af[b], self.ai[b], self.hist[b], self.runhist[b])

    # restart scoring at k0 while preserving reference and controller-latch history.
    # retain the current oracle reference so errors do not temporarily use the line.
    # retain the previous latch tick and code so the first scored code change uses its actual elapsed time.
    # clear the other accumulators as for reset.
    def restart(self, k0: int, reg) -> None:
        saved_reference = self.ref.copy() if self.ref is not None and self.spec.lock_reference_mode == 1 else None
        saved_latch = self.ai[:, :, AI_PREV_POP_REG:AI_PREV_POP_TICK + 1].copy()
        self.reset(k0, reg)
        self.ai[:, :, AI_PREV_POP_REG:AI_PREV_POP_TICK + 1] = saved_latch
        if saved_reference is not None:
            self.ref[...] = saved_reference
