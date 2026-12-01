# Device keys, evidence and residual records shared by the physical relations.
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable

import numpy as np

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
    def known(self, p: str) -> bool:
        return p in self.vals and p in self.given

    # store an SI array and the record of how it was computed.
    # `formula` is plain text.
    # `tex` is the same equation in LaTeX.
    # `eq` is an optional textbook equation number.
    # record the input paths for provenance.
    def set(self, p: str, v, relation: str, inputs, formula: str, note: str = "", *, tex: str, eq: str = "") -> None:
        self.vals[p] = np.asarray(v)
        self.given.add(p)
        self.derivations[p] = Derivation(p, relation, tuple(inputs), formula, note, tex, eq)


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


# max over the batch of |a - b| / |b| (0.0 for empty arrays).
def _max_rel_diff(a, b) -> float:
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    denominator = np.maximum(np.abs(b), 1e-300)
    return float(np.max(np.abs(a - b) / denominator)) if a.size else 0.0


# the member with the weakest provenance (a member without one counts as 'assumed').
def _weakest_member(ctx: RelationContext, members) -> str:
    from mrm.params.config import helper_evidence_rank
    return max(members, key=lambda m: helper_evidence_rank(ctx.prov.get(m, "assumed")))


# check a relation with every member given and resolve allowed disagreement.
# without a stated tolerance, accept residuals at or below 1e-9 without changing the inputs.
# with a stated tolerance, recompute the weakest member whenever the residual is inside it.
# record that decision.
# otherwise raise an error.
def _resolve_overdetermined(ctx: RelationContext, name: str, resid: float, members,
                            recompute: Callable[[str], None]) -> None:
    tolerance = ctx.tolerance.get(name)
    if tolerance is None:
        if resid <= _EXACT_RTOL:
            return
        raise OverdeterminedError(
            f"{name}: every member is given ({', '.join(members)}) and the relative residual is {resid:.3g}; leave one "
            f"member null (or tag it derived), or state relations.{name}.tolerance_rel")
    if resid > tolerance:
        raise OverdeterminedError(f"{name}: relative residual {resid:.3g} exceeds tolerance_rel {tolerance:g} "
                                  f"(members {', '.join(members)})")
    helper_weakest_evidence = _weakest_member(ctx, members)
    recompute(helper_weakest_evidence)
    derivation = ctx.derivations.get(helper_weakest_evidence)
    if derivation is not None:
        derivation.note = (f"overdetermined within tolerance_rel={tolerance:g} (residual {resid:.3g}); recomputed this member, the "
                  f"weakest provenance ({ctx.prov.get(helper_weakest_evidence)})")
    ctx.notes[name] = f"residual {resid:.3g} <= tolerance_rel {tolerance:g}; recomputed {helper_weakest_evidence}"
