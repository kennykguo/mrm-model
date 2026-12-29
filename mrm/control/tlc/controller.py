"""``tlc`` (a lazy entry in mrm.control.registry): the adapter between mrm's controller API and the TLC core (archive/tlc/ca25c5e/docs/TLC_PORT_SPEC_AND_PLAN.md 2.1).

mrm calls ``step`` every 10 us (LIGHTMATTER_2026: controller_interface.update_rate_hz = 100 kHz). The core runs on every
``core_every_n_edges``-th call (100 us, the source's control period): it consumes the monitor samples of the
previous block and plans ``core_every_n_edges`` heater samples for the next one. Each call emits one planned
sample, which reproduces the source's 100 kS/s heater stream with its dither. One core per world (B).

As in the source's driver, the first block's samples come from the start state (``core.helper_first_heater_plan``)
and the core first runs one block later, on a full block; the samples delivered at the first edge predate the start
and are dropped.

Units: the core speaks power fraction and GHz; :mod:`mrm.control.tlc.units` converts to DAC codes and pm.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from functools import partial

import numpy as np

from mrm.control.api import BaseController, ControllerSpec, Observation
from mrm.control.tlc.faithful_core import FaithfulCore
from mrm.control.tlc.sample_buffer import SampleBuffer
from mrm.control.tlc.stub_core import MODE_TRACK, StubCore
from mrm.control.tlc.telemetry_log import TelemetryLog
from mrm.control.tlc.units import HeaterLaw, helper_normalize_monitor_codes, physics_pm_per_ghz


# the stand-in core that holds the start command and adds the stub's own dither.
def assembly_stub_core(
    spec: ControllerSpec,  # spec = spec (mixed units) - controller interface with the ring count - type ControllerSpec
    *,
    ts: float,  # ts = T_s (s) - core period - type float
    n_out: int,  # n_out = n_out (samples) - heater samples planned per core step - type int
    params: TlcController.Params,  # params = params (mixed units) - adapter settings with the stub's dither amplitude - type TlcController.Params
) -> StubCore:  # return = core (mixed units) - one world's stub core - type StubCore
    # the stub needs only the ring count, the timing and its dither amplitude.
    return StubCore(spec.n_rings, ts=ts, n_out=n_out, dither_amp_u=params.dither_amp_u)


# the vendored ECE496 core of the given kind with LIGHTMATTER_2026 priors and the adapter's dither and second-arm settings.
def assembly_faithful_core(
    spec: ControllerSpec,  # spec = spec (mixed units) - controller interface with the nominal design - type ControllerSpec
    *,
    ts: float,  # ts = T_s (s) - core period - type float
    n_out: int,  # n_out = n_out (samples) - heater samples planned per core step - type int
    params: TlcController.Params,  # params = params (mixed units) - adapter settings with the dither and second-arm options - type TlcController.Params
    kind: str,  # kind = kind (1) - tlc for the source TLC, pi for its BaselinePI - type str
) -> FaithfulCore:  # return = core (mixed units) - one world's vendored core behind the adapter interface - type FaithfulCore
    # the adapter forwards its dither and second-arm settings to the core unchanged.
    return FaithfulCore(spec, ts=ts, n_out=n_out, kind=kind, dither_shape=params.dither_shape,
                        tone_plan=params.tone_plan, cp_overrides=params.cp_overrides,
                        arm2=params.arm2, pp_overrides=params.pp_overrides)


#: core name -> factory(spec, *, ts, n_out, params) returning an object with the StubCore interface
CORES = {
    "stub": assembly_stub_core,
    "faithful": partial(assembly_faithful_core, kind="tlc"),           # the vendored ECE496 TLC with LIGHTMATTER_2026 priors
    "faithful_pi": partial(assembly_faithful_core, kind="pi"),         # the source's BaselinePI (same B1/B2/B3/B8, PI only)
}
START_MODES = ("warm", "cold")
PD_FAULT_VALUES = {1: np.nan, 2: 0.31, 3: None}     # source PDFault kinds; 3 = one LSB below full scale


# top every ring up to the largest count of its world at this edge with NaN (missing, B2), so a withheld
# sample (an ADC drop) keeps the ring's later samples on their true time slots instead of shifting them.
# axes - B = worlds, N = rings, M = sample slots per edge.
def helper_pad_to_common_count(
    samples: np.ndarray,  # samples = y (1) - monitor level of each sample slot as a fraction of full scale - type float ndarray, shape (B, N, M)
    count: np.ndarray,  # count = m (samples) - new leading samples of each ring at this edge - type int ndarray, shape (B, N)
) -> tuple[
    np.ndarray,  # return[0] = padded (1) - samples with NaN in the slots between a ring's count and its world's largest count - type float64 ndarray, shape (B, N, M)
    np.ndarray,  # return[1] = top (samples) - the world's largest count repeated for each ring - type int64 ndarray, shape (B, N)
]:
    count = np.asarray(count, dtype=np.int64)
    top = count.max(axis=1, keepdims=True)
    # a slot is missing when it lies at or past the ring's count but below its world's largest count.
    slot = np.arange(samples.shape[-1])[None, None, :]
    missing = (slot >= count[..., None]) & (slot < top[..., None])
    return (
        np.where(missing, np.nan, np.asarray(samples, dtype=np.float64)),
        np.broadcast_to(top, count.shape).copy(),
    )


class TlcController(BaseController):
    """The ECE496 TLC behind a multirate adapter. ``core``: stub | faithful | faithful_pi."""
    name = "tlc"

    @dataclass
    class Params:
        core: str = "stub"
        core_every_n_edges: int = 10        # 10 x 10 us = the source's 100 us control period
        start_mode: str = "warm"            # warm: lock at the applied codes; cold: the core's acquisition
        dither_amp_u: float = 0.0           # stub only: dither amplitude in power fraction
        dither_shape: str = "sine"          # faithful cores: source B1 waveform (sine, square, three, triangle, qsine)
        tone_plan: str = "auto"             # faithful cores: auto (grid plan for sine, sampled otherwise) | sampled
        cp_overrides: dict | None = None    # second arm only: ControllerParams fields replaced a priori (disclosed)
        arm2: dict | None = None            # second arm only: LIGHTMATTER_2026 adaptations of the core (mrm.control.tlc.arm2)
        pp_overrides: dict | None = None    # second arm only: PlantParams priors replaced a priori (disclosed)
        buffer_capacity: int = 64           # monitor samples per ring per core block (LIGHTMATTER_2026: 25)
        force_fault_at_s: float | None = None   # R22: force the core's PI fallback at this time (faithful core)
        # R21 extension (spec 6, Q9): a PD fault injected at the controller boundary, as the source's PDFault:
        # kind 1 missing (NaN), 2 stuck at 0.31 of full scale, 3 saturated. pd_fault_ring < 0: off
        pd_fault_ring: int = -1
        pd_fault_t0_s: float = 0.0
        pd_fault_dur_s: float = 0.0
        pd_fault_kind: int = 1
        latency_ticks: int = 0

    # check the settings against the spec and build the timing, unit conversions, sample buffer and empty plan.
    # axes - B = worlds, N = rings.
    def reset(
        self: TlcController,  # self = controller (mixed units) - multirate adapter around one TLC core per world - type TlcController
        spec: ControllerSpec,  # spec = spec (mixed units) - controller channel layout, converter ranges and sampling schedule - type ControllerSpec
    ) -> None:  # return = None - stores the timing, heater law, pm-per-GHz factors, buffer, plan and logs on self - type None
        super().reset(spec)
        p = self.params
        # only registered cores have a factory.
        if p.core not in CORES:
            raise ValueError(f"tlc: unknown core {p.core!r}; available: {sorted(CORES)}")
        # the core must run on at least every edge.
        if p.core_every_n_edges < 1:
            raise ValueError(f"tlc: core_every_n_edges must be >= 1, got {p.core_every_n_edges}")
        # the core starts either locked or in its own acquisition.
        if p.start_mode not in START_MODES:
            raise ValueError(f"tlc: start_mode must be one of {START_MODES}, got {p.start_mode!r}")
        # an enabled PD fault needs a ring of this spec and a source fault kind.
        if p.pd_fault_ring >= 0 and (p.pd_fault_ring >= spec.n_rings or p.pd_fault_kind not in PD_FAULT_VALUES):
            raise ValueError(f"tlc: pd_fault_ring must be < {spec.n_rings} and pd_fault_kind in {sorted(PD_FAULT_VALUES)}")
        # every world's core needs the samples of all its rings at the same edge.
        if spec.schedule != "simultaneous":
            raise ValueError("tlc: needs controller_interface.schedule = simultaneous")
        # the core period is n_out controller periods.
        self.latency_ticks = int(p.latency_ticks)
        self.n_out = int(p.core_every_n_edges)
        self.core_ts = self.n_out * spec.helper_period_s
        self.heater_law = HeaterLaw(spec.heater_dac.code_min, spec.heater_dac.code_max)
        self.pm_per_ghz = self._physics_ring_pm_per_ghz(spec)
        self.buffer = SampleBuffer(spec.n_batch, spec.n_rings, p.buffer_capacity)
        # the cores start at the first step, when the applied heater codes are known.
        self.cores = None
        self.plan = self.assembly_zeros("B", "N", self.n_out)
        self.edge = 0
        self.core_step_us = 0.0
        self.fault_forced = False
        # no block start is known until monitor sample ticks arrive.
        self.block_t0 = None
        self.telemetry_log = TelemetryLog()

    # buffer this edge's monitor samples, run the cores at each core-period edge, and emit one planned heater sample.
    # axes - B = worlds, N = rings.
    def step(
        self: TlcController,  # self = controller (mixed units) - multirate adapter around one TLC core per world - type TlcController
        obs: Observation,  # obs = sample (mixed units) - released sensor readings, new-sample flags and active rings at this controller edge - type Observation
    ) -> dict[str, np.ndarray]:  # return = commands (codes) - heater DAC code of each world and ring under tx.heater - type dict[str, np.ndarray], shape (B, N)
        spec = self._validation_reset_spec()
        # the first step starts every world's core at the applied heater codes.
        if self.cores is None:
            self.cores = self._assembly_start_cores(obs)
        # the core reads monitor codes as a fraction of the ADC full scale.
        samples = helper_normalize_monitor_codes(obs["tx.monitor.samples"], spec.adc.full_scale_codes)
        if "monitor_valid" in obs.sensors:          # an invalid sample reaches the core as missing (B2: NaN)
            samples = np.where(np.asarray(obs.sensors["monitor_valid"], dtype=bool)[..., None], samples, np.nan)
        samples = self._helper_inject_pd_fault(samples, obs.helper_time_s)
        samples, count = helper_pad_to_common_count(samples, obs["tx.monitor.count"])
        self._helper_note_block_start(obs, count)
        self.buffer.helper_push_samples(samples, count)
        # k is this edge's position within the core period.
        k = self.edge % self.n_out
        # the first edge's samples predate the start, so they are dropped.
        if self.edge == 0:
            self.buffer.helper_drain_block()
            self.block_t0 = None
            self.telemetry_log.helper_record_row(obs.helper_time_s, self.telemetry())
        elif k == 0:
            # a full block has arrived, and it started one core period before this edge.
            self._helper_maybe_force_fault(obs.helper_time_s)
            self._helper_run_cores(obs.helper_time_s - self.core_ts)
            self.telemetry_log.helper_record_row(obs.helper_time_s, self.telemetry())
        self.edge += 1
        return {"tx.heater": self.heater_law.physics_code_from_power_fraction(self.plan[:, :, k])}

    # report each world's core telemetry in mrm units - modes, lock, estimates in pm, command and flags.
    # axes - B = worlds, N = rings.
    def telemetry(
        self: TlcController,  # self = controller (mixed units) - multirate adapter around one TLC core per world - type TlcController
    ) -> dict[str, np.ndarray]:  # return = telemetry (mixed units) - TLC state, estimates and flags keyed by name - type dict[str, np.ndarray], each shape (B, N)
        shape = self.helper_named_shape("B", "N")
        # before the first step a stub core supplies the start telemetry of every world.
        if self.cores is None:
            # the same start telemetry is repeated for each of the B worlds.
            last = [StubCore(shape[1], ts=1.0, n_out=1).last] * shape[0]
        else:
            # after the first step each world's core reports its own last telemetry.
            last = [c.last for c in self.cores]
        modes, u = self._helper_stack_core_telemetry(last, "modes", shape), self._helper_stack_core_telemetry(last, "u", shape)
        # estimates in GHz become pm through each ring's pm-per-GHz factor, and the rate also scales 1/s to 1/ms.
        return {
            "state": modes.astype(np.int64),
            "locked": modes == MODE_TRACK,
            "detuning_est_pm": self._helper_stack_core_telemetry(last, "delta_hat", shape) * self.pm_per_ghz,
            "integrator": u,
            "integrator_saturated": self.heater_law.validation_code_at_rail(u) & (self.cores is not None),
            "rate_est_pm_per_ms": self._helper_stack_core_telemetry(last, "rate_hat", shape) * self.pm_per_ghz * 1e-3,
            "sigma_pm": self._helper_stack_core_telemetry(last, "sigma", shape) * self.pm_per_ghz,
            "dither_amp_pm": self._helper_stack_core_telemetry(last, "amp", shape) * self.pm_per_ghz,
            "eff_learned": self._helper_stack_core_telemetry(last, "eff", shape),
            "squelch": self._helper_stack_core_telemetry(last, "squelch", shape) > 0,
            "fault": self._helper_stack_core_telemetry(last, "fault", shape) > 0,
            "core_step_us": np.full(shape, self.core_step_us),
        }

    # -- internals --
    # one telemetry field of every world's core, broadcast to each world's rings and stacked over worlds.
    # axes - B = worlds, N = rings.
    @staticmethod
    def _helper_stack_core_telemetry(
        last: list,  # last = last (mixed units) - each world's core telemetry dict, length B - type list
        key: str,  # key = key (1) - telemetry field to stack - type str
        shape: tuple,  # shape = (B, N) (1) - worlds and rings of the controller - type tuple
    ) -> np.ndarray:  # return = values (field units) - the field of every world and ring - type float64 ndarray, shape (B, N)
        absent = {"eff": 1.0}                    # BaselinePI's last omits the estimator fields: report 0 (eff 1)
        # a missing field reads as its absent value, scalars broadcast over the rings.
        return np.stack([np.broadcast_to(np.asarray(d.get(key, absent.get(key, 0.0)), dtype=np.float64),
                                         shape[1:]) for d in last])

    # build one core per world, start it warm at the applied codes or cold, and take its first block's plan.
    # axes - B = worlds, N = rings.
    def _assembly_start_cores(
        self: TlcController,  # self = controller (mixed units) - multirate adapter around one TLC core per world - type TlcController
        obs: Observation,  # obs = sample (mixed units) - first released sensor readings with the applied heater codes - type Observation
    ) -> list:  # return = cores (mixed units) - one started core per world, length B - type list
        spec, p = self._validation_reset_spec(), self.params
        make = CORES[p.core]
        cores = [make(spec, ts=self.core_ts, n_out=self.n_out, params=p) for _ in range(spec.n_batch)]
        u0 = self.heater_law.physics_power_fraction_from_code(obs["tx.heater.applied"])
        for b, core in enumerate(cores):
            # a warm core locks at the applied command, a cold core runs its own acquisition.
            if p.start_mode == "warm":
                core.assembly_warm_start_state(u0[b])
            else:
                # the only other start mode is cold.
                core.assembly_cold_start_state()
        # each core plans (n_out, N), transposed to the (N, n_out) layout of self.plan.
        self.plan = np.stack([np.asarray(c.helper_first_heater_plan(obs.helper_time_s), dtype=np.float64).T for c in cores])
        return cores

    # replace one ring's monitor samples by the source PDFault value while the fault window is open.
    # axes - B = worlds, N = rings, M = sample slots per edge.
    def _helper_inject_pd_fault(
        self: TlcController,  # self = controller (mixed units) - multirate adapter around one TLC core per world - type TlcController
        samples: np.ndarray,  # samples = y (1) - monitor level of each sample slot as a fraction of full scale - type float ndarray, shape (B, N, M)
        t_s: float,  # t_s = t (s) - time of this controller edge - type float
    ) -> np.ndarray:  # return = samples (1) - the samples with the faulted ring overwritten inside the window - type float ndarray, shape (B, N, M)
        p = self.params
        # outside [t0, t0 + duration) or with the fault off the samples pass unchanged.
        if p.pd_fault_ring < 0 or not p.pd_fault_t0_s <= t_s < p.pd_fault_t0_s + p.pd_fault_dur_s:
            return samples
        value = PD_FAULT_VALUES[p.pd_fault_kind]
        # kind 3 is a saturated PD with no fixed value in the table.
        if value is None:
            # one LSB below full scale is 1 - 1 / y_fs.
            value = 1.0 - 1.0 / self._validation_reset_spec().adc.full_scale_codes
        out = np.array(samples, dtype=np.float64)
        out[:, p.pd_fault_ring, :] = value
        return out

    # switch every core to its PI fallback once, at the first core step at or after force_fault_at_s.
    def _helper_maybe_force_fault(
        self: TlcController,  # self = controller (mixed units) - multirate adapter around one TLC core per world - type TlcController
        t_s: float,  # t_s = t (s) - time of this core-period edge - type float
    ) -> None:  # return = None - forces each core's fault state and remembers that it did - type None
        at = self.params.force_fault_at_s
        # the fault is forced once, when its time has come.
        if at is not None and t_s >= at and not self.fault_forced:
            # every world's core enters its fault state at the same edge.
            for core in self.cores:
                core.helper_force_fault()
            self.fault_forced = True

    # remember, per world, when the block's first monitor sample was taken (the centre of its integration
    # window, from tx.monitor.sample_ticks), so the core's sample times carry the ADC's age, not the edge's.
    # axes - B = worlds, N = rings.
    def _helper_note_block_start(
        self: TlcController,  # self = controller (mixed units) - multirate adapter around one TLC core per world - type TlcController
        obs: Observation,  # obs = sample (mixed units) - released sensor readings with the sample ticks when exposed - type Observation
        count: np.ndarray,  # count = m (samples) - new samples of each ring at this edge - type int64 ndarray, shape (B, N)
    ) -> None:  # return = None - stores the block start time of each world in block_t0 - type None
        # the start is noted once per block, from the first edge with samples, and only with sample ticks exposed.
        if self.block_t0 is not None or not np.any(count > 0) or "tx.monitor.sample_ticks" not in obs.sensors:
            return
        spec = self._validation_reset_spec()
        first = np.asarray(obs.sensors["tx.monitor.sample_ticks"])[..., 0].astype(np.float64)       # (B, N)
        # the world's earliest first sample, ignoring rings without one.
        first = np.where(count > 0, first, np.inf).min(axis=1)
        # the block start is the integration-window centre, half a window before the first sample tick.
        self.block_t0 = (first - 0.5 * spec.adc.integration_window_ticks) * spec.tick_s

    # run every world's core on the drained block and store its plan for the next block.
    # t_block_start is the fallback block start (edge time minus one core period) when the sample ticks are
    # not exposed; otherwise each world's block starts at its first sample's time.
    # axes - B = worlds, N = rings.
    def _helper_run_cores(
        self: TlcController,  # self = controller (mixed units) - multirate adapter around one TLC core per world - type TlcController
        t_block_start: float,  # t_block_start = t_b (s) - fallback start time of the block - type float
    ) -> None:  # return = None - stores each world's next-block plan and the mean core step time in us - type None
        data, fill = self.buffer.helper_drain_block()
        # measured block starts take precedence over the edge-based fallback.
        starts = self.block_t0 if self.block_t0 is not None else np.full(len(self.cores), t_block_start)
        self.block_t0 = None
        t0 = time.perf_counter()
        # each world's core consumes only the slots its rings filled.
        for b, core in enumerate(self.cores):
            k = int(fill[b].max())                  # rings padded to a common count (helper_pad_to_common_count)
            # the core takes (K, N) samples and returns its (n_out, N) plan, stored as (N, n_out).
            seq = np.asarray(core.helper_plan_next_block(data[b, :, :k].T, float(starts[b])), dtype=np.float64)
            self.plan[b] = seq.T
        # mean wall time per world's core step, seconds to microseconds.
        self.core_step_us = (time.perf_counter() - t0) * 1e6 / len(self.cores)

    # pm per GHz at each ring's assigned line (NaN without line_grid knowledge).
    # axes - N = rings.
    @staticmethod
    def _physics_ring_pm_per_ghz(
        spec: ControllerSpec,  # spec = spec (mixed units) - controller interface with the line grid and ring-to-line map when known - type ControllerSpec
    ) -> np.ndarray:  # return = dlambda_df (pm/GHz) - wavelength change per GHz at each ring's line, NaN without the grid - type float64 ndarray, shape (N,)
        # without the line grid the conversion is unknown.
        if spec.line_grid_hz is None:
            return np.full(spec.n_rings, np.nan)
        grid = np.asarray(spec.line_grid_hz, dtype=np.float64)
        # an undeclared map puts ring n on line n.
        r2l = np.asarray(spec.ring_to_line if spec.ring_to_line is not None else np.arange(spec.n_rings))
        # lambda^2 / c at each ring's line frequency.
        return physics_pm_per_ghz(grid[r2l])


class TlcPiController(TlcController):
    """``tlc_pi``: the source's BaselinePI (B1/B2/B3/B8 with a PI loop) behind the same adapter."""
    name = "tlc_pi"

    @dataclass
    class Params(TlcController.Params):
        core: str = "faithful_pi"


#: the second arm's a-priori settings (archive/tlc/ca25c5e/docs/tlc/SUMMARY.md, "Tuned TLC"): dither capped at 0.15 GHz, the UKF's DC
#: scale held stiff once a ring has settled, and red-side waiting re-lock for a ring lost at its heater floor
ARM2_CP_OVERRIDES = {"dither_max": 0.15, "dither_nominal": 0.15, "dither_min": 0.05}
ARM2_OPTIONS = {"stiff_scale_rel": 0.005, "stiff_settle_s": 0.03, "red_wait_s": 0.05}


# a fresh copy of the second arm's ControllerParams overrides, so each Params instance owns its mapping.
def assembly_arm2_cp_overrides(
) -> dict:  # return = cp_overrides (GHz) - dither limits of the second arm keyed by ControllerParams field - type dict
    # a copy keeps the module defaults unchanged when one controller edits its params.
    return dict(ARM2_CP_OVERRIDES)


# a fresh copy of the second arm's adaptation options, so each Params instance owns its mapping.
def assembly_arm2_options(
) -> dict:  # return = arm2 (mixed units) - the second arm's Arm2Options fields and values - type dict
    # a copy keeps the module defaults unchanged when one controller edits its params.
    return dict(ARM2_OPTIONS)


class TlcArm2Controller(TlcController):
    """``tlc_arm2``: the TLC with the disclosed LIGHTMATTER_2026 adaptations (second arm) as defaults; ``tlc`` stays faithful."""
    name = "tlc_arm2"

    @dataclass
    class Params(TlcController.Params):
        core: str = "faithful"
        cp_overrides: dict | None = field(default_factory=assembly_arm2_cp_overrides)
        arm2: dict | None = field(default_factory=assembly_arm2_options)
