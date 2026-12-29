# benchmark an ideal controller that can read the true plant state.
# `physics_oracle_target` finds the largest optical modulation amplitude, OMA, among detunings that pass the thermal stability test.
# detuning is lambda_res - lambda_line, so positive means the resonance is red of the laser.
# `validation_reachable` checks whether the heater and shared supply can hold that point.
# a penalty against an unreachable target reflects a plant limit.
# hold the heater command fixed and require Z_opt(0) dP_abs/dT_R < 1, with any requested margin.
# the optical thermal resistance is in K/W and the absorption derivative is in W/K.
# the search uses the exact bus optics of the sampled world, then refines its grid optimum.
# the unrestricted optimum is reported too.
# in lightmatter_2026_eight_ring_transmitter nominal the optimum is +103 to +105 pm.
# this is also the unrestricted optimum, so the stability restriction costs no OMA at those nominal conditions.
# `Oracle` holds the target with true-state LQR and feed-forward.
# it uses thermal lag states, commands in the actuator pipeline, and the remaining resonance disturbance.
# the disturbance rate starts at zero and resets when the target changes.
# an integral term corrects linearization error.
# unreachable points use the nearest code instead of accumulating integral error.
# this is a reference benchmark.
# truth_fed prevents registry use as an ordinary controller.
# the runner supplies TruthState at each controller edge.
# OMA here is measured at the bus output after downstream rings.
# the engine and static replicas use their own through-port optimum calculations, so their OMA references differ slightly.
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np
from numpy.typing import ArrayLike

from mrm.control import models as linear_models
from mrm.control.baselines.kalman_lqg import assembly_lqg_design
from mrm.control.interface.observations import Observation
from mrm.control.interface.specification import ControllerSpec
from mrm.params.configuration.records import Config

__all__ = ["TruthState", "OracleTarget", "physics_oracle_target", "physics_oma_penalty_db", "physics_reloma_db", "validation_reachable", "Oracle"]

_PM = 1e12                 # m -> pm
_Y_DETUNING = 1            # LinearModel output row - detuning_m (m)
_U_DISTURBANCE = 1         # LinearModel input column - ring_temperature_disturbance_k (K)


# data types
# plant Truth at a controller edge (for the oracle only).
# tick — plant tick of the edge.
# x — (B, M) thermal lag states in ThermalSystem order (the state at the edge).
# t_ring_k — (B, N) ring-mode temperatures (K).
# conditions — one `mrm.control.models.Conditions` per world (line wavelengths and chip powers after the scenario, NRZ levels, data statistics, base temperature).
# heater_applied — (B, N) latched heater codes (used at the first step).
@dataclass
class TruthState:
    tick: int
    x: np.ndarray
    t_ring_k: np.ndarray
    conditions: list
    heater_applied: np.ndarray | None = None


# the oracle's target, every array (B, N) per world and ring.
# detuning_m — the OMA-optimal stable detuning (m).
# oma_w — its OMA (W).
# oma_unrestricted_w and detuning_unrestricted_m — the optimum without the stability restriction.
# p_in_w — bus power at the ring on its line (W).
# reloma_db = 10 log10(OMA / P_in) (dB).
# loop_gain — Z_opt dP_abs/dT_R at the target (< 1).
# heater_code — the static heater code (float).
# reachable — True where the heater can hold the target (`validation_reachable`).
# an OMA penalty against an unreachable target measures the world, not the controller.
# static — the StaticPoint of each world at its target.
@dataclass(frozen=True)
class OracleTarget:
    detuning_m: np.ndarray
    oma_w: np.ndarray
    oma_unrestricted_w: np.ndarray
    detuning_unrestricted_m: np.ndarray
    p_in_w: np.ndarray
    reloma_db: np.ndarray
    loop_gain: np.ndarray
    heater_code: np.ndarray
    reachable: np.ndarray | None = None
    static: list = field(default_factory=list, repr=False)


# static target, metric
# (N,) True where the heater can hold world `sp` (a models.StaticPoint of PlantParams `pp`).
# Three conditions must hold —
# heater power > 0 (the ring is not already red of the target with the heater off).
# the code is strictly inside the DAC range with dP/dcode > 0 (not clipped, not in the driver's compliance).
# the array supply can deliver the whole bank (`StaticPoint.supply_scale` = 1 — total power within array.heater_total_power_max_w AND total current within array.heater_supply_current_max_a).
# Above either limit the supply droops every heater, and then no ring of the world is reachable.
# axes - N = rings.
def validation_reachable(
    pp: linear_models.PlantParams,  # pp = bank (mixed units) - realized device parameters with the heater DAC range - type PlantParams
    sp: linear_models.StaticPoint,  # sp = operating point (mixed units) - static point of one world with heater codes, powers, slopes and supply scale - type StaticPoint
) -> np.ndarray:  # return = reachable (1) - True where the heater can hold the ring's target, shape (N,) - type bool ndarray
    heater = pp.heater
    # the ring needs positive heater power and a code strictly inside the DAC range, so that the code is not clipped.
    ok = ((np.asarray(sp.heater_power_w) > 0) & (np.asarray(sp.heater_code) > float(heater.code_min) + 0.5)
          & (np.asarray(sp.heater_code) < float(heater.code_max) - 0.5))
    # when every dP/dcode is finite, a positive slope shows that the driver is not in its compliance.
    if np.all(np.isfinite(np.asarray(sp.dp_dcode, float))):
        ok &= np.asarray(sp.dp_dcode) > 0
    # a supply scale below 1 droops every heater, so no ring of the world is reachable.
    if float(getattr(sp, "supply_scale", 1.0)) < 1.0 - 1e-9:
        ok[:] = False
    return ok


# the oracle's target in every world of the TRUE PlantParams `pp`.
# conditions — one Conditions per world, or None to take each world's nominal conditions from `cfg` (`models.assembly_conditions_from_config`).
# stable_margin — the target's loop gain must be below 1 - stable_margin.
# axes - B = worlds, N = rings.
def physics_oracle_target(
    pp: linear_models.PlantParams,  # pp = bank (mixed units) - TRUE realized device parameters of every world - type PlantParams
    conditions: Sequence[linear_models.Conditions] | None,  # conditions = conditions (mixed units) - one Conditions per world, or None for each world's nominal conditions from cfg - type Sequence[Conditions] or None
    *,
    stable_margin: float = 0.0,  # stable_margin = margin (1) - the target's loop gain must be below 1 - stable_margin - type float
    cfg: Config | None = None,  # cfg = config (declared units) - configuration for the nominal conditions when conditions is None - type Config or None
) -> OracleTarget:  # return = target (mixed units) - OMA-optimal stable target of every world and ring - type OracleTarget
    B, N = int(pp.batch), int(pp.n_rings)
    out = {k: np.zeros((B, N)) for k in ("detuning_m", "oma_w", "oma_unrestricted_w", "detuning_unrestricted_m",
                                         "p_in_w", "loop_gain", "heater_code")}
    reachable_points = np.zeros((B, N), bool)
    statics = []
    for b in range(B):
        # without explicit conditions, each world uses its nominal conditions from cfg.
        world_conditions = (linear_models.assembly_conditions_from_config(pp, b,
            cfg=cfg) if conditions is None else conditions[b])
        # the OMA-optimal detuning that passes the stability test, and the unrestricted optimum.
        det_m, oma_w, oma_u_w, det_u_m = linear_models.solver_oma_optimal_detuning(pp, b, cond=world_conditions,
                                                                           stable_margin=stable_margin)
        # the static operating point at that detuning gives the input power, loop gain and heater code.
        operating_point = linear_models.solver_static_point(pp, b, det_m, cond=world_conditions)
        statics.append(operating_point)
        # record the target and its operating point for world b.
        (out["detuning_m"][b], out["oma_w"][b], out["oma_unrestricted_w"][b],
         out["detuning_unrestricted_m"][b]) = det_m, oma_w, oma_u_w, det_u_m
        out["p_in_w"][b] = operating_point.p_in_w
        out["loop_gain"][b] = operating_point.loop_gain_opt
        out["heater_code"][b] = operating_point.heater_code
        reachable_points[b] = validation_reachable(pp, operating_point)
    return OracleTarget(detuning_m=out["detuning_m"], oma_w=out["oma_w"], oma_unrestricted_w=out["oma_unrestricted_w"],
                        detuning_unrestricted_m=out["detuning_unrestricted_m"], p_in_w=out["p_in_w"],
                        reloma_db=physics_reloma_db(out["oma_w"], out["p_in_w"]), loop_gain=out["loop_gain"],
                        heater_code=out["heater_code"], reachable=reachable_points, static=statics)


# relOMA = OMA / P_in in dB, with P_in the power of the ring's line at the ring (W).
# P_in is the reference of the printed definition ("1 mW of laser into the MRM", Bunandar, Hot Chips 37, slide 16).
# the OMA of `physics_oracle_target` is measured at the bus output, after the downstream rings.
# so this relOMA is a little lower than the through-port relOMA of the replicas and of the engine (about 0.35 dB at lightmatter_2026_eight_ring_transmitter nominal. see archive/docs/handoff/replicas.md, "Findings the predictions reveal", item 7).
def physics_reloma_db(
    oma_w: ArrayLike,  # oma_w = OMA (W) - optical modulation amplitude at the bus output - type array-like broadcastable with p_in_w
    p_in_w: ArrayLike,  # p_in_w = P_in (W) - power of the ring's line at the ring - type array-like broadcastable with oma_w
) -> np.ndarray:  # return = relOMA (dB) - 10 log10(OMA / P_in) with the broadcast shape of the inputs - type float64 ndarray
    # relOMA = 10 log10(OMA / P_in), with OMA floored at 1e-300 W so that zero OMA stays finite.
    return 10.0 * np.log10(np.maximum(np.asarray(oma_w, float), 1e-300) / np.asarray(p_in_w, float))


# oMA penalty against the oracle at the same instant — 10 log10(OMA_oracle / OMA) in dB.
# the penalty is >= 0 when the controller is worse than the oracle.
# OMA 0 gives +inf.
def physics_oma_penalty_db(
    oma_w: ArrayLike,  # oma_w = OMA (W) - controller OMA at each instant - type array-like broadcastable with oracle_oma_w
    oracle_oma_w: ArrayLike,  # oracle_oma_w = OMA_oracle (W) - oracle OMA at the same instants - type array-like broadcastable with oma_w
) -> np.ndarray:  # return = penalty (dB) - 10 log10(OMA_oracle / OMA), +inf where OMA is 0, with the broadcast shape - type float64 ndarray
    oma = np.asarray(oma_w, float)
    # OMA 0 gives +inf by design, so the division-by-zero warning is silenced.
    with np.errstate(divide="ignore"):
        # penalty = 10 log10(OMA_oracle / OMA), and a non-positive OMA becomes 0 so that its penalty is +inf.
        return 10.0 * np.log10(np.asarray(oracle_oma_w, float) / np.where(oma > 0, oma, 0.0))


# dynamic hold
# hold the best stable OMA point with access to true plant state.
# `stable_margin` lowers the allowed thermal loop gain.
# q_pm and r_codes set LQR error and effort scales.
# larger scales reduce their weights.
# `ki_per_step` integrates true detuning error to correct model gain error.
# when retargeting is enabled, re-solve a world's target after power, wavelength, junction levels, or ones density move beyond the tolerances.
# limit redesigns with retarget_min_ticks.
# designs and actuator delay lines are kept per world.
class Oracle:

    name = "oracle"        # controller name
    truth_fed = True       # reads Truth - mrm.control.registry refuses to register or create it
    latency_ticks = 0      # compute latency - the command of an edge latches at once (mrm/control/api.py, "Timing")
    fast_kernel = None     # no per-ADC-sample kernel - the runner calls step() at each controller edge

    # store the TRUE plant, its configuration and the hold settings until reset designs the controller.
    def __init__(
        self: Oracle,  # self = oracle (1) - controller being configured - type Oracle
        pp: linear_models.PlantParams | None = None,  # pp = bank (mixed units) - TRUE realized device parameters, or None to supply them at reset - type PlantParams or None
        cfg: Config | None = None,  # cfg = config (declared units) - device configuration, or None to supply it at reset - type Config or None
        *,
        stable_margin: float = 0.0,  # stable_margin = margin (1) - the target's loop gain must be below 1 - stable_margin - type float
        q_pm: float = 0.5,  # q_pm = q (pm) - LQR detuning error scale, where a larger scale lowers its weight - type float
        r_codes: float = 400.0,  # r_codes = r (codes) - LQR heater effort scale, where a larger scale lowers its weight - type float
        ki_per_step: float = 0.3,  # ki_per_step = ki (1) - integral gain on the true detuning error per controller edge - type float
        retarget: bool = True,  # retarget = retarget (1) - whether to re-solve a world's target when its conditions move - type bool
        retarget_power_frac: float = 2e-3,  # retarget_power_frac = power tolerance (1) - relative chip power change that triggers a retarget - type float
        retarget_lambda_m: float = 0.2e-12,  # retarget_lambda_m = wavelength tolerance (m) - line wavelength change that triggers a retarget - type float
        retarget_v: float = 2e-3,  # retarget_v = level tolerance (V) - junction drive level change that triggers a retarget - type float
        retarget_min_ticks: int = 200,  # retarget_min_ticks = interval (ticks) - minimum ticks between two retargets of one world - type int
    ) -> None:  # return = None - the settings are stored on the oracle - type None
        # keep the constructor's plant and configuration as defaults for reset.
        self._pp0, self._cfg0 = pp, cfg
        self.stable_margin = float(stable_margin)
        self.q_pm = float(q_pm)
        self.r_codes = float(r_codes)
        self.ki_per_step = float(ki_per_step)
        self.retarget = bool(retarget)
        # the retarget tolerances are a relative power, a wavelength in metres and a drive level in volts.
        self.retarget_tol = (float(retarget_power_frac), float(retarget_lambda_m), float(retarget_v))
        self.retarget_min_ticks = int(retarget_min_ticks)
        # there is no specification until reset, and no retarget yet.
        self.spec = None
        self.n_retargets = 0

    # per-world design
    # solve the target of world b at conditions `cond` and design the LQR on its true linear model.
    def _assembly_design_world(
        self: Oracle,  # self = oracle (1) - controller holding the per-world designs - type Oracle
        b: int,  # b = world (1) - device realization to design - type int
        cond: linear_models.Conditions,  # cond = conditions (mixed units) - operating conditions of world b - type Conditions
    ) -> None:  # return = None - the design, target and delay line of world b are updated in place - type None
        pp, spec = self.pp, self.spec
        N = int(pp.n_rings)
        optimal_detuning, oma, _, _ = linear_models.solver_oma_optimal_detuning(pp, b, cond=cond,
            stable_margin=self.stable_margin)
        ring_models = linear_models.assembly_linear_bank_models(self.cfg, linear_models.OperatingPoint(detuning_m=optimal_detuning),
                                                   spec.helper_period_s, latency_ticks=self.latency_ticks,
                                                   measurement="none", pp=pp, b=b, cond=cond)
        design = assembly_lqg_design(ring_models, q_pm=self.q_pm, r_codes=self.r_codes, kalman=False)   # full state - no filter
        old_design = self.designs[b]
        self.designs[b] = design
        self.lag_maps[b] = [linear_models.helper_ring_block_lags(pp, b, n) for n in range(N)]
        # c_R - ring temperature (K) per grouped thermal state = (detuning per state) / (detuning per kelvin)
        self.ring_k_per_state[b] = [ring_model.Cc[_Y_DETUNING] / ring_model.Dc[_Y_DETUNING,
            _U_DISTURBANCE] for ring_model in ring_models]
        self.det_target[b] = optimal_detuning
        self.oma_target[b] = oma
        self.reach[b] = validation_reachable(pp, ring_models[0].op)
        self.design_conditions[b] = cond
        # a first design starts bumpless from the code in the register, and a redesign re-references the commands in flight.
        if old_design is None:
            self.bumpless[b] = True               # first design - start from the code in the register
        else:
            # retarget - the commands in flight change reference.
            # the integral (the linearization's gain error) carries over, and the new model's feed-forward moves the ring to the new equilibrium at once.
            self.delay_line[b] = self.delay_line[b] + (old_design.u0 - design.u0)[:, None]

    # targets from the TRUE world at the conditions of `truth`.
    # LQR + feed-forward on the true linear model.
    # `truth_pp` / `cfg` default to the constructor's.
    # with `truth` None (a runner that calls reset(spec) only) the design waits for the first step's TruthState.
    def reset(
        self: Oracle,  # self = oracle (1) - controller being reset - type Oracle
        spec: ControllerSpec,  # spec = spec (mixed units) - controller channel layout, ranges and clock - type ControllerSpec
        truth_pp: linear_models.PlantParams | None = None,  # truth_pp = bank (mixed units) - TRUE realized device parameters, or None for the constructor's - type PlantParams or None
        truth: TruthState | None = None,  # truth = truth (mixed units) - plant state at the first edge, or None to design at the first step - type TruthState or None
        cfg: Config | None = None,  # cfg = config (declared units) - device configuration, or None for the constructor's - type Config or None
    ) -> None:  # return = None - the oracle is reset in place - type None
        self.spec = spec
        # arguments of reset take precedence over the constructor's defaults.
        self.cfg = self._cfg0 if cfg is None else cfg
        # the TRUE plant parameters also default to the constructor's.
        self.pp = pp = self._pp0 if truth_pp is None else truth_pp
        # the oracle designs on the TRUE plant, so it cannot run without it.
        if pp is None:
            raise ValueError("Oracle needs the TRUE PlantParams (reset(spec, truth_pp, ...) or Oracle(pp=...))")
        self._designed = False
        # without truth, the design waits for the first step's TruthState.
        if truth is None:
            return
        self._assembly_design_all(truth)

    # design every world and fill the delay lines with the codes now in the registers.
    def _assembly_design_all(
        self: Oracle,  # self = oracle (1) - controller being designed - type Oracle
        truth: TruthState,  # truth = truth (mixed units) - plant state whose conditions and latched codes start the design - type TruthState
    ) -> None:  # return = None - designs, delay lines and integrators are initialized in place - type None
        spec, pp = self.spec, self.pp
        B, N = int(pp.batch), int(pp.n_rings)
        # the controller specification and the TRUE plant must describe the same worlds and rings.
        if (spec.n_batch, spec.n_rings) != (B, N):
            raise ValueError(f"spec is (B, N) = {(spec.n_batch, spec.n_rings)}, Truth {(B, N)}")
        # per-world designs, lag maps, temperature maps and design conditions start empty.
        self.designs = [None] * B
        self.lag_maps = [None] * B
        self.ring_k_per_state = [None] * B
        self.design_conditions = [None] * B
        # targets and reachability are (B, N) arrays, and every world starts bumpless.
        self.det_target = np.zeros((B, N))
        self.oma_target = np.zeros((B, N))
        self.reach = np.ones((B, N), bool)
        self.bumpless = np.ones(B, bool)
        # commands in flight (deviations from each world's u*), newest first - one (N, n_delay) array per world (the thermal block and the delay line may differ between worlds - sampled transport delay, ROM family)
        self.delay_line = [None] * B
        # design each world at the conditions of the first edge.
        for b in range(B):
            self._assembly_design_world(b, truth.conditions[b])
        # the latched heater codes start the delay lines, or each design's static code when none are given.
        applied = (np.asarray(truth.heater_applied, float) if truth.heater_applied is not None
                   else np.stack([design.u0 for design in self.designs]))
        # fill each delay line with the deviation of the code now in the register.
        for b in range(B):
            # the delay registers are the design's core states beyond its thermal states.
            design = self.designs[b]
            n_delay = design.nc - design.models[0].Ac.shape[0]
            self.delay_line[b] = np.repeat((applied[b] - design.u0)[:, None], n_delay, axis=1)
        # there is no disturbance history, the integral is zero and no retarget has happened.
        self._d_prev_pm = np.full((B, N), np.nan)
        self.integral_pm = np.zeros((B, N))
        # the DAC range limits the commanded codes.
        self.code_min = float(spec.heater_dac.code_min)
        self.code_max = float(spec.heater_dac.code_max)
        self._last_codes = np.zeros((B, N))
        self._last_retarget = np.full(B, -(1 << 62), np.int64)      # tick of the last retarget (none yet)
        self.n_retargets = 0
        self._designed = True

    # current target (detuning and OMA per world and ring. the other fields are not tracked after reset).
    @property
    def physics_target(
        self: Oracle,  # self = oracle (1) - designed controller holding the current targets - type Oracle
    ) -> OracleTarget:  # return = target (mixed units) - current detuning, OMA, heater code and reachability, with untracked fields NaN - type OracleTarget
        nan = np.full_like(self.det_target, np.nan)
        return OracleTarget(detuning_m=self.det_target.copy(), oma_w=self.oma_target.copy(), oma_unrestricted_w=nan,
                            detuning_unrestricted_m=nan, p_in_w=nan, reloma_db=nan, loop_gain=nan,
                            heater_code=np.stack([design.u0 for design in self.designs]),
                            reachable=self.reach.copy())

    # true when the conditions moved from `old` (the design's) to `new` by more than the retarget limits.
    def _validation_conditions_moved(
        self: Oracle,  # self = oracle (1) - controller holding the retarget tolerances - type Oracle
        old: linear_models.Conditions,  # old = conditions (mixed units) - conditions of the current design - type Conditions
        new: linear_models.Conditions,  # new = conditions (mixed units) - conditions at this edge - type Conditions
    ) -> bool:  # return = moved (1) - whether any condition moved beyond its retarget tolerance - type bool
        tol_power_frac, tol_lambda_m, tol_v = self.retarget_tol
        p_old_w = np.asarray(old.p_chip_w, float)
        # a relative chip power change beyond the tolerance moves the operating point.
        if np.any(np.abs(np.asarray(new.p_chip_w, float) - p_old_w) > tol_power_frac * np.maximum(p_old_w, 1e-30)):
            return True
        # a line wavelength shift beyond the tolerance moves the target.
        if np.any(np.abs(np.asarray(new.lam_m) - np.asarray(old.lam_m)) > tol_lambda_m):
            return True
        # a change of either junction drive level beyond the tolerance moves the operating point.
        if np.any(np.abs(np.asarray(new.v_lo) - np.asarray(old.v_lo)) > tol_v) or \
                np.any(np.abs(np.asarray(new.v_hi) - np.asarray(old.v_hi)) > tol_v):
            return True
        # a ones-density change beyond 1e-3 also moves the operating point.
        return bool(np.any(np.abs(np.asarray(new.rho) - np.asarray(old.rho)) > 1e-3))

    # one controller edge
    # the exact model state from Truth.
    # returns (z_dev, d_pm, err_pm) — z_dev, one (N, n_thermal) array per world of thermal states minus their values at the operating point.
    # d_pm (B, N), the disturbance d as pm of open-loop resonance shift.
    # err_pm (B, N), the true detuning error (pm).
    # axes - B = worlds, N = rings.
    def _physics_disturbance_pm(
        self: Oracle,  # self = oracle (1) - designed controller with its lag maps, delay lines and targets - type Oracle
        truth: TruthState,  # truth = truth (mixed units) - TRUE plant state at this edge - type TruthState
    ) -> tuple[
        list[np.ndarray],  # return[0] = z_dev (mixed units) - thermal states minus their operating-point values, one (N, n_thermal) array per world - type list of float64 ndarrays
        np.ndarray,  # return[1] = d_pm (pm) - disturbance d as open-loop resonance shift, shape (B, N) - type float64 ndarray
        np.ndarray,  # return[2] = err_pm (pm) - true detuning error, shape (B, N) - type float64 ndarray
    ]:
        B, N = self._last_codes.shape
        z_dev = []
        d_pm = np.zeros((B, N))
        err_pm = np.zeros((B, N))
        # reconstruct the model state of each world from the TRUE plant state.
        for b in range(B):
            design = self.designs[b]
            op_point = design.models[0].op
            n_thermal = design.models[0].Ac.shape[0]
            z_world = np.zeros((N, n_thermal))
            detuning_m = linear_models.physics_resonance_detuning_m(self.pp, b, truth.t_ring_k[b], truth.conditions[b])
            # group the plant lags of each ring into the states of its own thermal block.
            for n in range(N):
                lag_index, residue, source = self.lag_maps[b][n]
                # grouped state i equals x[lag_index[i]] / residue[i], with residue in K/W.
                z_lag = truth.x[b, lag_index] / residue
                # source 0 means heater and source 1 means waveguide, so each state is measured from its operating-point power.
                z_op = np.where(source == 0, op_point.heater_power_w[n], op_point.p_abs_w[n])
                # z = grouped state minus its value at the operating point.
                z_world[n, :lag_index.size] = z_lag - z_op
                if n_thermal > lag_index.size:          # heater settle-filter state (models._assembly_ring_model) - its
                    z_world[n, lag_index.size:] = self.delay_line[b][n, -1]  # input is the code leaving the line
                shift_m_per_k = design.models[n].Dc[_Y_DETUNING, _U_DISTURBANCE]
                # d (K) = (detuning - target) / s - c_R z, the ring temperature error that the model states do not explain.
                disturbance_k = ((detuning_m[n] - self.det_target[b, n]) / shift_m_per_k
                       - self.ring_k_per_state[b][n] @ z_world[n])
                # d in pm = d (K) * s (m/K) * 1e12, the open-loop resonance shift.
                d_pm[b, n] = disturbance_k * shift_m_per_k * _PM
                # the true detuning error in pm.
                err_pm[b, n] = (detuning_m[n] - self.det_target[b, n]) * _PM
            z_dev.append(z_world)
        return (
            z_dev,
            d_pm,
            err_pm,
        )

    # heater codes (B, N) for this edge from the exact state in `truth` (`obs` is not used).
    # axes - B = worlds, N = rings.
    def step(
        self: Oracle,  # self = oracle (1) - controller holding the designs and loop state - type Oracle
        obs: Observation,  # obs = sample (mixed units) - released sensor readings at this edge, not used by the oracle - type Observation
        truth: TruthState,  # truth = truth (mixed units) - TRUE plant state at this edge - type TruthState
    ) -> dict[str, np.ndarray]:  # return = commands (codes) - heater codes under tx.heater, shape (B, N) - type dict[str, np.ndarray]
        # the designs need the specification and plant from reset.
        if self.spec is None:
            raise RuntimeError("Oracle: call reset(spec, truth_pp, truth) first")
        # the oracle reads the TRUE thermal lag states and per-world conditions, which an ordinary observation lacks.
        if not (hasattr(truth, "x") and hasattr(truth, "conditions")):
            raise TypeError("Oracle.step needs a mrm.validation.oracle.TruthState (thermal lag states x, ring "
                            "temperatures, per-world Conditions); got " + type(truth).__name__)
        # a reset without truth designs at the first step.
        if not self._designed:
            self._assembly_design_all(truth)
        B, N = self._last_codes.shape
        if self.retarget:
            # re-solve the target of each world whose conditions moved, at most once per retarget_min_ticks.
            for b in range(B):
                # a world retargets after the minimum interval when its conditions moved beyond the tolerances.
                if (truth.tick - self._last_retarget[b] >= self.retarget_min_ticks
                        and self._validation_conditions_moved(self.design_conditions[b], truth.conditions[b])):
                    self._assembly_design_world(b, truth.conditions[b])
                    # d changes reference with the design (target, operating point, s, c_R).
                    # the change of d across the retarget is not a rate, so the rate of this edge is 0, as on the first edge.
                    self._d_prev_pm[b] = np.nan
                    self._last_retarget[b] = truth.tick
                    self.n_retargets += 1
        z_dev, d_pm, err_pm = self._physics_disturbance_pm(truth)
        # the disturbance rate is in pm per ms, so the controller period is converted to ms.
        period_ms = self.spec.helper_period_s * 1e3
        # rate = (d - d_prev) / period, zero when no previous d exists after a reset or retarget.
        d_rate_pm_per_ms = np.where(np.isfinite(self._d_prev_pm), (d_pm - self._d_prev_pm) / period_ms, 0.0)
        # a bumpless start also takes zero rate.
        d_rate_pm_per_ms = np.where(self.bumpless[:, None], 0.0, d_rate_pm_per_ms)
        self._d_prev_pm = d_pm
        # integral of the TRUE detuning error, added to d - it removes what the linearization gets wrong (the heater gain at a code far from the linearization point, the TCR) - with the exact d the loop is otherwise open in DC
        self.integral_pm = self.integral_pm + self.ki_per_step * err_pm
        codes = np.zeros((B, N))
        # each world has its own design and delay line, so its codes are computed separately.
        for b in range(B):
            design = self.designs[b]
            if self.bumpless[b]:
                # bumpless (re)start - the integrator takes the value that reproduces the code now in the register
                z_core = np.concatenate([z_dev[b], self.delay_line[b]], axis=1)[:, :design.nc]
                k_d = design.Kf[:, design.nc]                       # feedback gain on the d state
                rest = np.einsum("nz,nz->n", design.Kf[:, :design.nc], z_core) + k_d * d_pm[b]
                applied = design.u0 + self.delay_line[b][:, 0]
                k_d_safe = np.where(np.abs(k_d) > 0, k_d, 1.0)
                self.integral_pm[b] = np.where(np.abs(k_d) > 0, (design.u0 - applied - rest) / k_d_safe, 0.0)
                self.bumpless[b] = False
            # the augmented state stacks thermal states, delay registers, d + I, and the disturbance rate.
            # trim the vector to the design size.
            z_full = np.concatenate([z_dev[b], self.delay_line[b], (d_pm[b] + self.integral_pm[b])[:, None],
                                     d_rate_pm_per_ms[b][:, None]], axis=1)[:, :design.helper_state_count]
            code_deviation = -np.einsum("nz,nz->n", design.Kf, z_full)
            # an unreachable target (validation_reachable() - beyond the code range, no heater authority, bank over the supply) is not regulated - the oracle holds the code nearest to it (the range end) instead of winding up
            requested_code = np.where(self.reach[b], design.u0 + code_deviation, design.u0)
            codes[b] = np.clip(np.rint(np.nan_to_num(requested_code, nan=design.u0)), self.code_min, self.code_max)
            self.integral_pm[b] = np.where(self.reach[b], self.integral_pm[b], 0.0)
            self.delay_line[b] = np.concatenate([(codes[b] - design.u0)[:, None], self.delay_line[b][:, :-1]],
                                                axis=1)
        self._last_codes = codes
        return {"tx.heater": codes.astype(np.int64)}

    # telemetry — the target detuning (pm) and the integral term (pm) per world and ring.
    # axes - B = worlds, N = rings.
    def telemetry(
        self: Oracle,  # self = oracle (1) - designed controller with its targets and integrators - type Oracle
    ) -> dict[str, np.ndarray]:  # return = telemetry (pm) - target detuning and integral term, each of shape (B, N) - type dict[str, np.ndarray]
        # targets in m are reported in pm, and the integral term is already in pm.
        return {"detuning_est_pm": self.det_target * _PM, "integrator": self.integral_pm.copy()}
