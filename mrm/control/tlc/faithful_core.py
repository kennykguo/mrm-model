"""The vendored ECE496 core (``mrm.control.tlc.core``) behind the adapter's core interface (see stub_core.py).

One instance per world. Parameters come from :func:`mrm.control.tlc.priors.assembly_lightmatter_2026_priors` (nominal design
only), computed once per ControllerSpec. Differences from the source's own driver (``thermal_control/sim.py``):

- warm start: the source passes the TRUE detuning to ``TLC.warm_start``. A controller cannot know it, so the
  initial estimate is the core's own setpoint (B6 targets): mrm's warm start parks each ring at its lock point,
  and the UKF starts there with the source's variance and corrects within its first windows.
- timing: each block starts at its first monitor sample's time (the adapter), and the heater DAC latency is
  added to the dither delay the core assumes (``_helper_add_dac_latency``);
- the core's ``last`` telemetry only exists after its first step; before that the wrapper reports the start
  state (modes, command) with zero estimates;
- dither shape: ``dither_shape`` selects the source's B1 waveform (sine, square, three, triangle, qsine). A sampled
  shape needs tones at out_rate / N, so it uses ``tone_plan.assembly_sampled_tone_plan`` instead of the 250 Hz-grid sine plan;
  ``tone_plan="sampled"`` puts a sine on that plan too (separates the shape from the tone plan in a comparison);
- second arm (spec 6, Q1): ``cp_overrides`` replaces ControllerParams fields a priori (e.g. dither amplitude) and
  ``arm2`` switches on LIGHTMATTER_2026 adaptations of the core (:mod:`mrm.control.tlc.arm2`); ``pp_overrides`` replaces plant
  priors (e.g. crosstalk to every ring instead of the nearest three). Any run that sets either is the
  disclosed second arm, not the faithful baseline.
"""
from __future__ import annotations

import dataclasses

import numpy as np

from mrm.control.api import ControllerSpec
from mrm.control.tlc.core import TLC, BaselinePI
from mrm.control.tlc.priors import TlcPriors, assembly_lightmatter_2026_priors
from mrm.control.tlc.tone_plan import assembly_sampled_tone_plan

KINDS = {"tlc": TLC, "pi": BaselinePI}
DITHER_SHAPES = ("sine", "square", "three", "triangle", "qsine")      # source B1 (ae9556b)
TONE_PLANS = ("auto", "sampled")      # auto: the 250 Hz-grid plan for a sine, the sampled plan otherwise


_PRIORS: dict[str, TlcPriors] = {}
_PRIORS_MAX = 8


# assembly_lightmatter_2026_priors(spec), cached by the spec's fingerprint (shared by the B worlds and repeated resets).
def cache_priors_for_spec(
    spec: ControllerSpec,  # spec = spec (mixed units) - controller interface with the nominal design the priors are fitted to - type ControllerSpec
) -> TlcPriors:  # return = priors (mixed units) - the core's plant and controller parameters for this spec - type TlcPriors
    key = spec.helper_spec_fingerprint()
    # a new spec fits its priors once and keeps them for later worlds and resets.
    if key not in _PRIORS:
        # a full cache starts over so a long sweep over specs cannot grow it without bound.
        if len(_PRIORS) >= _PRIORS_MAX:
            _PRIORS.clear()
        _PRIORS[key] = assembly_lightmatter_2026_priors(spec)
    return _PRIORS[key]


class FaithfulCore:
    # build one world's core from the spec's priors, with the selected dither plan and any disclosed second-arm overrides.
    def __init__(
        self: FaithfulCore,  # self = core (mixed units) - one world's vendored TLC or PI core behind the adapter interface - type FaithfulCore
        spec: ControllerSpec,  # spec = spec (mixed units) - controller interface with the nominal design and heater DAC latency - type ControllerSpec
        *,
        ts: float,  # ts = T_s (s) - core period the adapter runs the core at - type float
        n_out: int,  # n_out = n_out (samples) - heater samples the adapter emits per core step - type int
        kind: str = "tlc",  # kind = kind (1) - core in KINDS, the source TLC or its BaselinePI - type str
        dither_shape: str = "sine",  # dither_shape = shape (1) - source B1 waveform name in DITHER_SHAPES - type str
        tone_plan: str = "auto",  # tone_plan = plan (1) - tone plan name in TONE_PLANS - type str
        cp_overrides: dict | None = None,  # cp_overrides = cp_overrides (mixed units) - ControllerParams fields replaced a priori, or None to keep them - type dict or None
        arm2: dict | None = None,  # arm2 = arm2 (mixed units) - Arm2Options fields for the second-arm TLC, or None for the vendored core - type dict or None
        pp_overrides: dict | None = None,  # pp_overrides = pp_overrides (mixed units) - PlantParams fields replaced a priori, or None to keep them - type dict or None
    ) -> None:  # return = None - stores the priors, the core, its ring count and its start telemetry on self - type None
        # an unknown waveform or tone plan has no source counterpart.
        if dither_shape not in DITHER_SHAPES:
            raise ValueError(f"faithful core: dither_shape must be one of {DITHER_SHAPES}, got {dither_shape!r}")
        # an unknown tone plan has no source counterpart either.
        if tone_plan not in TONE_PLANS:
            raise ValueError(f"faithful core: tone_plan must be one of {TONE_PLANS}, got {tone_plan!r}")
        pr = cache_priors_for_spec(spec)
        # a sampled waveform needs tones at out_rate / N, and a sampled sine is requested by name.
        if dither_shape != "sine" or tone_plan == "sampled":
            cp = dataclasses.replace(pr.cp, dither_shape=dither_shape, tone_freqs=assembly_sampled_tone_plan(pr.cp.n_rings))
            pr = dataclasses.replace(pr, cp=cp)
        # the second arm replaces controller fields before the core is built.
        if cp_overrides:
            pr = dataclasses.replace(pr, cp=dataclasses.replace(pr.cp, **cp_overrides))
        # the second arm replaces plant priors.
        if pp_overrides:
            # YAML lists become the tuples the frozen fields hold, other values pass unchanged.
            pr = dataclasses.replace(pr, pp=dataclasses.replace(pr.pp, **{k: tuple(v) if isinstance(v, list) else v
                                                                          for k, v in pp_overrides.items()}))
        # the adapter must call the core at the source's control period.
        if abs(ts - pr.cp.ts) > 1e-12:
            raise ValueError(f"faithful core: the adapter's core period {ts} s must be the source's {pr.cp.ts} s")
        # one core step must cover the source's planned output samples, ts * out_rate.
        if n_out != int(round(pr.cp.ts * pr.cp.out_rate)):
            raise ValueError(f"faithful core: {n_out} samples per core step, the source plans "
                             f"{int(round(pr.cp.ts * pr.cp.out_rate))}")
        self.priors = pr
        # the second-arm options subclass the TLC, so they cannot apply to the PI baseline.
        if arm2:
            # the PI baseline has no UKF or supervisor for the options to change.
            if kind != "tlc":
                raise ValueError("faithful core: arm2 options apply to the TLC only")
            from mrm.control.tlc.arm2 import Arm2Options, Arm2TLC
            self.ctl = Arm2TLC(pr.pp, pr.cp, options=Arm2Options.assembly_options_from_mapping(arm2))
        else:
            # without second-arm options the vendored core runs unchanged.
            self.ctl = KINDS[kind](pr.pp, pr.cp)
        # the heater DAC latency in seconds is latency_ticks * tick_s.
        self._helper_add_dac_latency(spec.heater_dac.latency_ticks * spec.tick_s)
        self.n = pr.cp.n_rings
        self.last = self._helper_start_telemetry(np.zeros(self.n))

    # start locked at the applied commands, with the core's own setpoints as the initial detuning estimates.
    # axes - N = rings.
    def assembly_warm_start_state(
        self: FaithfulCore,  # self = core (mixed units) - one world's vendored TLC or PI core behind the adapter interface - type FaithfulCore
        u0: np.ndarray,  # u0 = u_0 (1) - applied heater power fraction of each ring - type float64 ndarray, shape (N,)
    ) -> None:  # return = None - warm-starts the core and resets the start telemetry - type None
        self.ctl.helper_start_locked(np.asarray(u0, dtype=np.float64), np.asarray(self.ctl.sp.targets, dtype=np.float64))
        self.last = self._helper_start_telemetry(u0)

    # start the core's own acquisition from zero heater power.
    def assembly_cold_start_state(
        self: FaithfulCore,  # self = core (mixed units) - one world's vendored TLC or PI core behind the adapter interface - type FaithfulCore
    ) -> None:  # return = None - cold-starts the core and resets the start telemetry - type None
        self.ctl.helper_start_acquisition()
        self.last = self._helper_start_telemetry(np.zeros(self.n))

    # the source assumes its dither reaches the ring half an output sample late (ZOH); the LIGHTMATTER_2026 heater DAC adds
    # latency_s. both the lock-in reference and the dither-response model H use the delay, so H is rebuilt.
    def _helper_add_dac_latency(
        self: FaithfulCore,  # self = core (mixed units) - one world's vendored TLC or PI core behind the adapter interface - type FaithfulCore
        latency_s: float,  # latency_s = tau_dac (s) - heater DAC latency added to the source's dither delay - type float
    ) -> None:  # return = None - lengthens the core's output delay and rebuilds its dither-response model - type None
        # without latency the source's half-sample delay already holds.
        if latency_s <= 0:
            return
        # the total delay is the source's ZOH delay plus the DAC latency.
        self.ctl.out_delay += latency_s
        self.ctl.lockin.out_delay = self.ctl.out_delay
        self.ctl._assembly_controller_model()

    # R22: the supervisor's fault state, i.e. the PI fallback with a bumpless transfer (source B5).
    def helper_force_fault(
        self: FaithfulCore,  # self = core (mixed units) - one world's vendored TLC or PI core behind the adapter interface - type FaithfulCore
    ) -> None:  # return = None - switches the core's supervisor to its fault state - type None
        # the source supervisor performs the bumpless transfer itself.
        self.ctl.helper_force_fault()

    # the heater samples of the first block, from the start state, before any PD block was consumed.
    # axes - N = rings.
    def helper_first_heater_plan(
        self: FaithfulCore,  # self = core (mixed units) - one world's vendored TLC or PI core behind the adapter interface - type FaithfulCore
        t0: float,  # t0 = t_0 (s) - start time of the first block - type float
    ) -> np.ndarray:  # return = seq (1) - heater power fraction of each output sample and ring - type float64 ndarray, shape (n_out, N)
        # the source driver plans the first block with its output stage at full dither efficiency.
        seq, _, _ = self.ctl.out.helper_produce_output_samples(self.ctl.u_cmd, t0, self.ctl.dither, np.ones(self.n))
        return seq

    # consume one block of PD levels and plan the heater samples of the next block, as the source does.
    # axes - K = monitor samples in the block, N = rings.
    def helper_plan_next_block(
        self: FaithfulCore,  # self = core (mixed units) - one world's vendored TLC or PI core behind the adapter interface - type FaithfulCore
        pd: np.ndarray,  # pd = y (1) - monitor level of each sample and ring as a fraction of full scale, NaN when missing - type float64 ndarray, shape (K, N)
        t_block_start: float,  # t_block_start = t_b (s) - time of the block's first monitor sample - type float
    ) -> np.ndarray:  # return = seq (1) - heater power fraction of each output sample and ring for the next block - type float64 ndarray, shape (n_out, N)
        seq = self.ctl.helper_control_block_step(np.asarray(pd, dtype=np.float64), t_block_start)
        self.last = self.ctl.last
        return seq

    # the source's telemetry fields before the core's first step - start modes and command, zero estimates.
    # axes - N = rings.
    def _helper_start_telemetry(
        self: FaithfulCore,  # self = core (mixed units) - one world's vendored TLC or PI core behind the adapter interface - type FaithfulCore
        u: np.ndarray,  # u = u (1) - heater power fraction of each ring at the start - type float64 ndarray, shape (N,)
    ) -> dict:  # return = last (mixed units) - telemetry keyed like the source's last dict, each entry shape (N,) or a scalar fault flag - type dict
        z = np.zeros(self.n)
        return dict(delta_hat=z, rate_hat=z, sigma=z, modes=np.asarray(self.ctl.modes).copy(), u=np.array(u, float),
                    amp=z, squelch=np.zeros(self.n, dtype=bool), fault=False, eff=np.ones(self.n))
