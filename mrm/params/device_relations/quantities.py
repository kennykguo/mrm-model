# Device keys, evidence and residual records shared by the physical relations.
from __future__ import annotations

import math
from dataclasses import dataclass, field
from collections.abc import Callable, Sequence

import numpy as np
from numpy.typing import ArrayLike

_TWO_PI = 2.0 * math.pi
# relative residual accepted as "every member given and consistent" when the preset states no tolerance_rel (-)
_EXACT_RTOL = 1e-9


# geometry and optics (R3)
P_RADIUS = "ring.geometry.radius_um"                        # ring radius R (m)
P_NG = "ring.optics.n_g"                                    # group index
P_NEFF = "ring.optics.n_eff"                                # effective (phase) index
P_FSR_NM = "ring.optics.fsr_nm"                             # FSR in wavelength at the line (m)
P_FSR_THZ = "ring.optics.fsr_thz"                           # FSR in frequency (Hz)
P_OFFSET = "ring.optics.resonance_offset_nm"                # cold resonance offset blue of the line (m in SI)
P_OFFSET_T = "ring.optics.resonance_offset_ref_temp_c"      # temperature at which the offset is stated (K in SI)
P_ORDER = "ring.optics.order"                               # longitudinal mode order m
# thermo-optic slope (R1) — s(T) = s0 * (1 + beta * (T - T0))
P_S0 = "ring.thermal.dlambda_dt_pm_per_k"                   # s0 - dlambda/dT at T0, the thermo-optic anchor (m/K)
P_T0 = "ring.thermal.dlambda_dt_ref_ring_temp_c"            # T0 - ring temperature at which s0 is stated (K)
P_BETA = "ring.thermal.dlambda_dt_beta_per_k"               # beta - relative change of s per kelvin (1/K)
P_DNDT = "ring.optics.dn_eff_dt_per_k"                      # dn_eff/dT at T0 (1/K) - derived from s0, never given
P_ALPHA_L = "ring.optics.alpha_l_per_k"                     # linear thermal expansion of the ring length (1/K)
P_ALPHA_L_SLOPE = "ring.optics.alpha_l_slope_per_k2"        # dalpha_L/dT (1/K^2)
# heater (R2)
P_PFSR = "ring.heater.p_fsr_mw"                             # P_FSR - heater power for one FSR of tuning (W)
P_PFSR_T = "ring.heater.p_fsr_ref_temp_c"                   # temperature at which P_FSR was measured (K)
P_PFSR_LAM = "ring.heater.p_fsr_ref_wavelength_nm"          # wavelength of the line on which P_FSR was measured (m)
P_EFF = "ring.heater.efficiency_nm_per_mw"                  # heater tuning efficiency (m/W)
P_Z = "ring.thermal.z_heater_ring_k_per_mw"                 # Z_heater->ring(0) - DC ring temperature rise per watt of heater power (K/W)
P_TLOCK = "ring.thermal.t_ring_lock_c"                      # ring temperature at lock (K)
# quality factors and loss (R4)
P_QL = "ring.optics.q_loaded"                               # loaded Q
P_QI = "ring.optics.q_intrinsic"                            # intrinsic Q (from the intrinsic loss alone)
P_QT = "ring.optics.q_through"                              # Q of the through (input) coupler
P_QD = "ring.optics.q_drop"                                 # Q of the drop coupler
P_XD = "ring.optics.kappa_d_over_kappa"                     # x_d = Q_L / Q_d, the drop share of the total decay
P_ETA = "ring.optics.heat_fraction"                         # eta - share of the intrinsic loss that heats the ring
# loss-budget components — power attenuation alpha, in 1/m in SI (the keys are in dB/cm)
_LOSS_BUDGET = "ring.optics.loss_budget."
P_A_FCA = _LOSS_BUDGET + "alpha_fca_db_per_cm"
P_A_OTH = _LOSS_BUDGET + "alpha_other_abs_db_per_cm"
P_A_SCA = _LOSS_BUDGET + "alpha_scatter_db_per_cm"
P_A_RAD = _LOSS_BUDGET + "alpha_bend_radiation_db_per_cm"
LOSS_COMPONENTS = (P_A_FCA, P_A_OTH, P_A_SCA, P_A_RAD)
# the line wavelength and the cold-resonance wavelength (realize records how they come from the channel plan)
_LAMBDA_LINE = "derived.optics.lambda_line_m"
_LAMBDA_RES_COLD = "derived.optics.lambda_res_cold_m"

# R5 assigns one config key to each I/O channel latency.
# temperature sensors use the temp_sensors table.
# the controller declares Controller.latency_ticks in code.
LATENCY_OWNERS = {
    "tx.monitor": "ring.monitor.adc_latency_s",
    "tx.heater": "ring.heater.latency_s",
    "tx.bias": "ring.bias_dac.latency_s",
    "heater.readback": "ring.heater.readback.latency_s",
    "rx.error_count": "datapath.error_count_latency_s",
}


# shared LaTeX formulas use the symbols defined in mrm.params.symbols
_TEX_R = r"R = \frac{c}{2\pi\, n_g\, \Delta f_{\mathrm{FSR}}}"
_TEX_NG = r"n_g = \frac{c}{2\pi R\, \Delta f_{\mathrm{FSR}}}"
_TEX_FSR = r"\Delta f_{\mathrm{FSR}} = \frac{c}{n_g L}"
_TEX_EFF = r"\eta_{\mathrm{tune}} = \frac{\Delta\lambda_{\mathrm{FSR,meas}}}{P_{\mathrm{FSR}}}"
_TEX_PFSR = r"P_{\mathrm{FSR}} = \frac{\Delta\lambda_{\mathrm{FSR,meas}}}{\eta_{\mathrm{tune}}}"
_TEX_QI = r"Q_{\mathrm{int}} = \frac{2\pi\, n_g}{\lambda_{r0}\,\alpha_{\mathrm{int}}}"
_TEX_ETA = r"\eta_{\mathrm{heat}} = \frac{\alpha_{\mathrm{FCA}} + \alpha_{\mathrm{other}}}{\alpha_{\mathrm{int}}}"
_TEX_QL = r"\frac{1}{Q_L} = \frac{1}{Q_{\mathrm{int}}} + \frac{1}{Q_t} + \frac{1}{Q_d}"
_TEX_OMEGA = r"\omega = 2\pi c/\lambda_{r0}"


# given relation members disagree beyond the allowed relative tolerance.
class OverdeterminedError(ValueError):
    pass


# a relation has more free members than equations.
class UnderdeterminedError(ValueError):
    pass


# how one derived quantity was computed (`mrm params explain` prints it).
@dataclass
class Derivation:
    path: str                   # config path or derived.* name of the value
    relation: str               # name of the relation that computed it
    inputs: tuple[str, ...]     # paths of the values it was computed from (its provenance is the weakest of theirs)
    formula: str                # the formula in plain text
    note: str = ""
    # the same formula in LaTeX (symbols of mrm.params.symbols - the variable map renders it) and the number of the textbook equation it is, or follows from (lightmatter-capstone chapters 0-5 - "" when it is not there)
    formula_tex: str = ""
    eq: str = ""


# SI values, known paths, and options shared by the relation solvers.
# `vals` maps config paths and derived names to arrays, usually shaped `(B, N)` for B worlds and N rings.
# `given` includes original inputs and values already solved.
# `prov` stores provenance.
# each computed value also gets a `Derivation` record for the parameter table and explain command.
# geometry holds come from the nominal device in each world.
# they keep the mask radius and mode order fixed while device errors change optical properties.
@dataclass
class RelationContext:
    vals: dict[str, np.ndarray]
    given: set[str]
    prov: dict[str, str]
    tolerance: dict[str, float] = field(default_factory=dict)   # relation name -> stated tolerance_rel
    dt: float | None = None                 # plant tick sim.dt_plant_s (s), for the latencies in ticks (R5)
    latency_scale: np.ndarray | float = 1.0  # per-world factor on every I/O latency (uncertainty)
    derivations: dict[str, Derivation] = field(default_factory=dict)
    # relation name -> how an overdetermined relation was settled (the member that was recomputed)
    notes: dict[str, str] = field(default_factory=dict)
    # realize supplies anchors from the nominal-geometry relation solve.
    # the radius anchor uses m, and every sampled device retains the same integer order.
    # anchor arrays have shape (B,N).
    # kappa2_through and kappa2_drop are power fractions (1).
    # alpha_i_per_m is intrinsic power loss in inverse metres. The two dln_kappa2 changes are dimensionless.
    radius_hold: np.ndarray | None = None
    order_hold: np.ndarray | None = None
    coupling_anchor: dict | None = None

    # true when path `p` has a value (given in the config or already computed).
    def helper_has_value(
        self: RelationContext,  # self = context (mixed SI units) - values and evidence accumulated while solving the device - type RelationContext
        path: str,  # path = key (1) - preset or derived name of the physical quantity - type str scalar
    ) -> (
        bool  # return = available (1) - whether this path has a supplied or solved value - type bool scalar
    ):
        return path in self.vals and path in self.given

    # store an SI array and the record of how it was computed.
    # `formula` is plain text.
    # `tex` is the same equation in LaTeX.
    # `eq` is an optional textbook equation number.
    # record the input paths for provenance.
    def packing_derived_value(
        self: RelationContext,  # self = context (mixed SI units) - values and evidence accumulated while solving the device - type RelationContext
        path: str,  # path = key (1) - preset or derived name of the physical quantity - type str scalar
        value: ArrayLike,  # value = value (quantity SI units) - scalar or broadcast array for this record - type ArrayLike
        relation: str,  # relation = constraint (1) - identifier of the equation that produced this value - type str scalar
        inputs: Sequence[str],  # inputs = sources (1) - ordered paths of the input values used by the equation - type Sequence[str]
        formula: str,  # formula = equation (1) - expression printed by the parameter explanation command - type str scalar
        note: str = '',  # note = qualification (1) - measurement or geometry assumption attached to this result - type str scalar
        *,
        tex: str,  # tex = equation (1) - mathematical expression displayed in the variable map - type str scalar
        eq: str = '',  # eq = reference (1) - optional source equation number - type str scalar
    ) -> (
        None  # return = None - store the value and its equation in the device context - type None
    ):
        self.vals[path] = np.asarray(value)
        self.given.add(path)
        self.derivations[path] = Derivation(path, relation, tuple(inputs), formula, note, tex, eq)


# one group of related values with a solver and a residual check.
# `members` lists config paths.
# the solver fills free members in place.
# the residual reports the largest relative equation error over the batch.
@dataclass(frozen=True)
class Relation:
    name: str
    members: tuple[str, ...]
    solver: Callable[[RelationContext], None]
    residual: Callable[[dict], float]
    doc: str


# Compare both sides of an equation in the same units over every world and ring.
def validation_relative_difference(
    actual: ArrayLike,  # actual = computed (reference units) - value on the calculated side of the equation, broadcast against the reference - type ArrayLike
    reference: ArrayLike,  # reference = anchor (actual units) - independently supplied or reconstructed comparison value, broadcast against the calculation - type ArrayLike
) -> (
    float  # return = closure (1) - largest absolute discrepancy divided by the reference magnitude, zero for an empty batch - type float scalar
):
    measured, expected = np.broadcast_arrays(np.asarray(actual, float), np.asarray(reference, float))
    # An empty batch has no equation violation. A nonfinite operand can never establish closure.
    if not measured.size:
        return 0.0
    # A missing or infinite comparison value cannot certify a physical identity.
    if not (np.all(np.isfinite(measured)) and np.all(np.isfinite(expected))):
        # Infinite error makes the later closure threshold reject the batch.
        return math.inf
    # Scale by the reference magnitude. A zero reference needs a positive floor to expose any discrepancy.
    denominator = np.maximum(np.abs(expected), 1e-300)
    return float(np.max(np.abs(measured - expected) / denominator))


# Select the least certain input. The first listed member settles a tie.
def helper_weakest_anchor(
    ctx: RelationContext,  # ctx = device (mixed SI units) - known measurements, solved values and their provenance for the current devices - type RelationContext
    members: Sequence[str],  # members = keys (1) - candidate paths in tie-breaking order - type Sequence[str]
) -> (
    str  # return = key (1) - first candidate with the weakest source label - type str scalar
):
    from mrm.params.config import helper_evidence_rank
    # Larger ranks mean weaker sources. An undocumented preset value counts as assumed.
    ranks = {path: helper_evidence_rank(ctx.prov.get(path, "assumed")) for path in members}
    return max(members, key=ranks.__getitem__)


# Reconcile redundant inputs only within the preset's stated relative tolerance.
def solver_redundant_relation(
    ctx: RelationContext,  # ctx = device (mixed SI units) - known measurements, solved values and their provenance for the current devices - type RelationContext
    name: str,  # name = relation (1) - constraint identifier used by tolerances and the saved explanation - type str scalar
    resid: float,  # resid = error (1) - worst relative discrepancy across the current devices - type float scalar
    members: Sequence[str],  # members = keys (1) - candidate paths in tie-breaking order - type Sequence[str]
    recompute: Callable[[str], None],  # recompute = solve (1) - callback replacing the chosen input with the value implied by the other constraints - type Callable[[str], None]
) -> (
    None  # return = None - accept consistent inputs or replace the weakest input and record the decision - type None
):
    tolerance = ctx.tolerance.get(name)
    # A nonfinite discrepancy cannot establish that two measurements describe the same device.
    if not math.isfinite(resid):
        raise OverdeterminedError(f"{name}: nonfinite relative residual for {', '.join(members)}")
    # Without a declared tolerance, accept only roundoff and keep all supplied values.
    if tolerance is None:
        # The default allows only numerical roundoff when all physical inputs have been supplied.
        if resid <= _EXACT_RTOL:
            # Within that floor each supplied input remains its own measurement.
            return
        # A larger mismatch needs a free member or a documented tolerance.
        raise OverdeterminedError(
            f"{name}: every member is given ({', '.join(members)}) and the relative residual is {resid:.3g}; leave one "
            f"member null (or tag it derived), or state relations.{name}.tolerance_rel")
    # Outside the stated tolerance these inputs describe incompatible devices.
    if not math.isfinite(tolerance) or resid > tolerance:
        raise OverdeterminedError(f"{name}: relative residual {resid:.3g} exceeds tolerance_rel {tolerance:g} "
                                  f"(members {', '.join(members)})")
    weakest = helper_weakest_anchor(ctx, members)
    recompute(weakest)
    derivation = ctx.derivations.get(weakest)
    # The explanation for the replaced value should identify which source yielded and why.
    if derivation is not None:
        decision = (f"overdetermined within tolerance_rel={tolerance:g} (residual {resid:.3g}); recomputed this member, "
                    f"the weakest provenance ({ctx.prov.get(weakest, 'assumed')})")
        derivation.note = " ".join(filter(None, (derivation.note, decision)))
    ctx.notes[name] = f"residual {resid:.3g} <= tolerance_rel {tolerance:g}; recomputed {weakest}"
