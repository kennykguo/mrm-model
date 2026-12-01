# Describe the scoring reference and allocate accumulators for the requested worlds.
from __future__ import annotations

from mrm.core.device_inputs import helper_design_getter
from mrm.core.timing import validation_duration_ticks
from mrm.core.options import helper_option_value

import math
from dataclasses import dataclass, fields
from typing import Any, Mapping

import numpy as np
from numpy.typing import ArrayLike

from mrm.sim.scoring.accumulate import (
    packing_clear_world_scores,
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

    # Check that each requested score has a physical reference and a usable measurement interval.
    def __post_init__(
        self: MetricsSpec,  # self = settings (mixed units) - reference wavelength choice, lock thresholds, error window and histogram settings - type MetricsSpec
    ) -> (
        None  # return = None - check the reference and measurement definitions and fix the threshold order - type None
    ):
        # The exported modulation uses through-port OMA divided by power entering the ring.
        if self.reloma_definition != "oma_over_pin":
            # A different normalization would give a different quantity under the same result name.
            raise ValueError("metrics.reloma_definition: only oma_over_pin (relOMA = OMA / P_in) is defined")
        # Wrong-line detection needs a defined policy for permuting the ring assignments.
        if self.allowed_assignments not in ("fixed", "cyclic", "any"):
            # Each allowed policy has a corresponding integer code in the scoring kernel.
            raise ValueError("metrics.allowed_assignments must be fixed, cyclic or any")
        # The reentry band must fit inside a positive, finite outer lock band.
        if not (math.isfinite(self.lock_threshold_pm) and self.lock_threshold_pm > 0 and 0 <= self.hysteresis_pm < self.lock_threshold_pm):
            # A reversed band could count a ring as relocked while still outside the loss-of-lock threshold.
            raise ValueError("need finite lock_threshold_pm > 0 and 0 <= hysteresis_pm < lock_threshold_pm")
        # A lock error needs either the laser, a fixed target or an optical optimum as its reference.
        if self.lock_reference not in LOCK_REFERENCES:
            # Identify the choices that actually supply a reference detuning.
            raise ValueError(f"metrics.lock_reference must be one of {LOCK_REFERENCES}")
        # The moving reference comes from an independent search for stable optical modulation.
        if self.lock_reference == "oracle" and not self.oracle:
            # Turning off that search leaves the requested operating point undefined.
            raise ValueError("lock_reference='oracle' needs the oracle (oracle=True)")
        # A fixed operating-point reference requires a target for the participating rings.
        if self.lock_reference == "target" and self.lock_target_pm is None:
            # Report the missing input before any lock times are calculated.
            raise ValueError("lock_reference='target' needs lock_target_pm (pm, scalar or (B, N))")
        # An experiment that omits extra error budgets still measures time beyond its main lock threshold.
        thresholds = tuple(float(x) for x in self.time_above_pm) or (self.lock_threshold_pm,)
        # Each duration needs a different, finite threshold on the nonnegative absolute-error axis.
        if any(not math.isfinite(t) or t < 0 for t in thresholds) or len(set(thresholds)) != len(thresholds):
            # Repeated thresholds would store more than one counter under the same result key.
            raise ValueError("time_above_pm needs distinct, finite, nonnegative thresholds")
        # A window has a finite positive duration, or zero when the experiment disables windowed readings.
        if not math.isfinite(self.ber_sample_period_s) or self.ber_sample_period_s < 0:
            # Negative or infinite periods cannot be located on the plant clock.
            raise ValueError("BER observation periods must be finite and nonnegative")
        # The accepted fraction of erroneous bits is bounded by zero and one.
        if not math.isfinite(self.ber_limit) or not 0 <= self.ber_limit <= 1:
            # Reject limits that could make a window comparison meaningless.
            raise ValueError("BER acceptance limit must be a probability between zero and one")
        # Both the central and outer histogram grids need a finite, positive distance between edges.
        if not all(math.isfinite(w) and w > 0 for w in (self.fine_bin_pm, self.coarse_bin_pm)):
            # Zero width would make the index calculation undefined.
            raise ValueError("histogram bin widths must be positive and finite")
        # The compiled buffer reserves a fixed number of per-threshold counters.
        if len(thresholds) > N_ABOVE_MAX:
            # A larger list would overwrite another counter in that buffer.
            raise ValueError(f"at most {N_ABOVE_MAX} time_above thresholds")
        # Keep the threshold order so the reader can match each counter to its original error budget.
        object.__setattr__(self, "time_above_pm", thresholds)

    # 0 — a fixed reference (line or target, from MetricsState.ref). 1 — the oracle's operating point.
    @property
    def packing_lock_reference_mode(
        self: MetricsSpec,  # self = settings (mixed units) - reference wavelength choice, lock thresholds, error window and histogram settings - type MetricsSpec
    ) -> (
        int  # return = mode (1) - one when a moving optical optimum supplies the operating reference, zero for a fixed reference - type int scalar
    ):
        # Only the optical optimum can change during a scored interval.
        return 1 if self.lock_reference == "oracle" else 0

    # the fixed lock reference (B, N) in m — zeros for 'line' and 'oracle' (the kernel fills the oracle's), lock_target_pm for 'target'.
    def packing_reference_detuning(
        self: MetricsSpec,  # self = settings (mixed units) - reference wavelength choice, lock thresholds, error window and histogram settings - type MetricsSpec
        batch: int,  # batch = worlds (1) - count of independent banks scored together - type int scalar
        n_rings: int,  # n_rings = rings (1) - number of coupled rings in each bank - type int scalar
    ) -> (
        np.ndarray  # return = reference (m) - initial detuning for each ring with shape (worlds, rings) - type np.ndarray
    ):
        # The laser line has zero detuning. The oracle starts from zero and supplies its own reference later.
        if self.lock_reference != "target":
            # Each world and ring gets its own reference slot.
            return np.zeros((batch, n_rings))
        target = np.broadcast_to(np.asarray(self.lock_target_pm, float), (batch, n_rings))
        # One undefined target would leave that ring without a measurable lock error.
        if not np.isfinite(target).all():
            # Validate after broadcasting so every scored ring is covered.
            raise ValueError("the lock target in pm must be finite for every measured ring")
        # Convert picometers to meters in writable, contiguous storage used by the compiled plant.
        return np.array(target * 1e-12, dtype=np.float64, order="C", copy=True)

    # read metrics.* from a Config (or a mapping).
    # keyword arguments override.
    @classmethod
    def assembly_scoring_settings(
        cls: type[MetricsSpec],  # cls = settings class (1) - constructor for the resolved scoring choices - type type[MetricsSpec]
        cfg: Any,  # cfg = device (mixed units) - resolved parameter provider or raw mapping of metric settings - type Any
        **overrides: Any,  # overrides = choices (setting units) - experiment values taking precedence over device defaults - type Any
    ) -> (
        'MetricsSpec'  # return = settings (mixed units) - measurement definitions after resolving device defaults and experiment choices - type MetricsSpec
    ):
        settings = {}
        reader = helper_design_getter(cfg)
        # Read all supported scoring fields, including the BER limit and optional histogram settings.
        for field in fields(cls):
            name = field.name
            # Metric settings share the metrics group in both device files and flattened inputs.
            key = "metrics." + name
            # Raw YAML can contain nested settings or dotted overrides of those settings.
            if isinstance(cfg, Mapping):
                value = helper_option_value(cfg, key)
            else:
                # A resolved device supplies its native-unit reader. An absent provider leaves the class defaults in effect.
                value = reader(key, None) if reader is not None else None
            # A raw parameter leaf may carry source information alongside its numerical value.
            if isinstance(value, Mapping) and "value" in value:
                value = value["value"]
            # A missing setting inherits the default declared above.
            if value is not None:
                # The three conventional scalar budgets can also arrive as numerical text in a device file.
                settings[name] = float(value) if name in ("lock_threshold_pm", "hysteresis_pm", "ber_sample_period_s") else value
        settings.update(overrides)
        return cls(**settings)

    # allowed_assignments as the kernel's code — 0 fixed, 1 cyclic, 2 any.
    @property
    def packing_assignment_mode(
        self: MetricsSpec,  # self = settings (mixed units) - reference wavelength choice, lock thresholds, error window and histogram settings - type MetricsSpec
    ) -> (
        int  # return = mode (1) - allowed line assignments encoded as fixed, cyclic or unrestricted for the compiled scorer - type int scalar
    ):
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
    def assembly_score_buffers(
        cls: type[MetricsState],  # cls = state class (1) - constructor for the per-world measurement buffers - type type[MetricsState]
        spec: MetricsSpec,  # spec = settings (mixed units) - reference wavelength choice, lock thresholds, error window and histogram settings - type MetricsSpec
        batch: int,  # batch = worlds (1) - count of independent banks scored together - type int scalar
        n_rings: int,  # n_rings = rings (1) - number of coupled rings in each bank - type int scalar
        dt_s: float,  # dt_s = dt (s/tick) - time elapsed during one plant tick - type float scalar
        *,
        fwhm_max_m: float,  # fwhm_max_m = linewidth (m) - largest full optical linewidth at half maximum among the rings - type float scalar
        fsr_max_m: float,  # fsr_max_m = spacing (m) - largest free spectral range used to cover adjacent orders - type float scalar
        code_lo: int,  # code_lo = lower (codes) - smallest allowed heater register - type int scalar
        code_hi: int,  # code_hi = upper (codes) - largest allowed heater register - type int scalar
        histogram: bool | None = None,  # histogram = enabled (1) - optional override for collecting detuning bin counts - type bool | None
    ) -> (
        'MetricsState'  # return = state (mixed units) - settings, score arrays and shared detuning edges ready to initialize - type MetricsState
    ):
        # The caller can turn off histogram storage without changing the measurement definition on the device.
        hist_on = spec.histogram if histogram is None else bool(histogram)
        mpf = np.zeros(NMP_F)
        mpi = np.zeros(NMP_I, np.int64)
        mpf[MP_DT] = dt_s
        # The wavelength engine measures detuning in meters while the experiment states uncertainty budgets in picometers.
        mpf[MP_THR] = spec.lock_threshold_pm * 1e-12
        mpf[MP_HYST] = spec.hysteresis_pm * 1e-12
        # Window acceptance compares the predicted error fraction directly with this probability.
        mpf[MP_BER_LIMIT] = spec.ber_limit
        fine_bin = spec.fine_bin_pm * 1e-12
        coarse_bin = spec.coarse_bin_pm * 1e-12
        fine_half_width = math.ceil(2.0 * fwhm_max_m / fine_bin) * fine_bin
        coarse_half_width = max(0.5 * fsr_max_m, fine_half_width + coarse_bin)
        fine_bins = int(round(2.0 * fine_half_width / fine_bin))
        # Round the coarse extent outward to cover at least the requested half free spectral range.
        coarse_bins = int(math.ceil((coarse_half_width - fine_half_width) / coarse_bin))
        mpf[MP_FINE_W] = fine_half_width
        mpf[MP_FINE_BIN] = fine_bin
        mpf[MP_COARSE_W] = fine_half_width + coarse_bins * coarse_bin
        mpf[MP_COARSE_BIN] = coarse_bin
        # Each time-above counter is paired with exactly one user-supplied error budget.
        for i, t in enumerate(spec.time_above_pm):
            # Convert from picometers to the same meters used for the instantaneous lock error.
            mpf[MP_ABOVE0 + i] = t * 1e-12
        # Integer settings select the compiled grid and fix the clock interval for a full BER reading.
        mpi[MPI_HIST] = int(hist_on)
        mpi[MPI_NFINE] = fine_bins
        mpi[MPI_NCOARSE] = coarse_bins
        mpi[MPI_BER_WIN] = validation_duration_ticks(spec.ber_sample_period_s, dt_s, "metrics.ber_sample_period_s")
        mpi[MPI_N_ABOVE] = len(spec.time_above_pm)
        mpi[MPI_CODE_LO] = int(code_lo)
        # Both hardware endpoint codes count toward time spent at a heater rail.
        mpi[MPI_CODE_HI] = int(code_hi)
        # Underflow and overflow add two bins. A disabled histogram keeps a one-bin placeholder for the kernel.
        histogram_bins = (fine_bins + 2 * coarse_bins + 2) if hist_on else 1
        buffer_bytes = batch * n_rings * histogram_bins * 8
        # Each count is a signed 64-bit integer. Large Monte Carlo batches multiply storage by worlds and rings.
        if hist_on and buffer_bytes > 1024 ** 3:
            # Report the requested size before trying to allocate a histogram beyond the storage budget.
            raise MemoryError(f"detuning histogram needs {buffer_bytes / 1e9:.1f} GB; pass histogram=False")
        edges = None
        # Build the physical boundaries only for runs that collect histogram counts.
        if hist_on:
            # Anchor the fine and coarse intervals at the same boundaries used for endpoint classification.
            left = -fine_half_width - coarse_bin * np.arange(coarse_bins, 0, -1)
            fine = -fine_half_width + fine_bin * np.arange(fine_bins + 1)
            right = fine_half_width + coarse_bin * np.arange(1, coarse_bins + 1)
            edges = np.concatenate([[-np.inf], left, fine, right, [np.inf]])
        # Each bank owns its counters and reference. The ring banks share only the bin edges and settings.
        return cls(spec=spec, mpf=mpf, mpi=mpi, af=np.zeros((batch, n_rings, NAF)),
                   ai=np.zeros((batch, n_rings, NAI), np.int64), hist=np.zeros((batch, n_rings, histogram_bins),
                       np.int64),
                   runhist=np.zeros((batch, n_rings, N_RUNHIST), np.int64), dt_s=float(dt_s), hist_edges_m=edges,
                   ref=spec.packing_reference_detuning(batch, n_rings))

    # clear every world's accumulators at the reset tick k0.
    # reg (B, N) — the initial heater registers.
    def packing_clear_scores(
        self: MetricsState,  # self = state (mixed units) - per-world score buffers and their reference detunings - type MetricsState
        k0: int,  # k0 = start (ticks) - absolute clock edge where the scored interval begins - type int scalar
        reg: ArrayLike,  # reg = registers (codes) - heater settings at the scoring boundary, shape (worlds, rings) - type ArrayLike
    ) -> (
        None  # return = None - reset each bank’s counters and reference for a new run at this tick - type None
    ):
        reg = np.asarray(reg, np.int64)
        # Full reset restores the declared reference, including the initial zero before an oracle measurement.
        if self.ref is not None:
            self.ref[...] = self.spec.packing_reference_detuning(*self.ref.shape)
        # The compiled initializer operates on the ring rows of one independent world at a time.
        for b in range(self.af.shape[0]):
            packing_clear_world_scores(np.int64(k0), reg[b], self.af[b], self.ai[b], self.hist[b], self.runhist[b])

    # restart scoring at k0 while preserving reference and controller-latch history.
    # retain the current oracle reference so errors do not temporarily use the line.
    # retain the previous latch tick and code so the first scored code change uses its actual elapsed time.
    # clear the other accumulators as for reset.
    def packing_restart_scoring(
        self: MetricsState,  # self = state (mixed units) - per-world score buffers and their reference detunings - type MetricsState
        k0: int,  # k0 = start (ticks) - absolute clock edge where the scored interval begins - type int scalar
        reg: ArrayLike,  # reg = registers (codes) - heater settings at the scoring boundary, shape (worlds, rings) - type ArrayLike
    ) -> (
        None  # return = None - start a new measurement interval with the current optical reference and preceding heater latch - type None
    ):
        # A moving oracle reference already measured during warmup should carry across the scoring boundary.
        saved_reference = self.ref.copy() if self.ref is not None and self.spec.packing_lock_reference_mode == 1 else None
        # Retain the preceding latch code and tick together so the first measured command slew has the correct duration.
        saved_latch = self.ai[:, :, AI_PREV_POP_REG:AI_PREV_POP_TICK + 1].copy()
        self.packing_clear_scores(k0, reg)
        self.ai[:, :, AI_PREV_POP_REG:AI_PREV_POP_TICK + 1] = saved_latch
        # Restore the measured oracle detuning after clearing counters and fixed-reference storage.
        if saved_reference is not None:
            self.ref[...] = saved_reference
