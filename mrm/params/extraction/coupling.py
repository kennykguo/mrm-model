# extract how much power passes between a ring and each bus waveguide.
# `io_extract_coupling` saves power coupling K^2 versus wavelength and gap.
# `solver_design_gaps` converts Q and notch targets into through and drop gaps.
# this is an offline calculation.
# the control simulator loads the saved results.
# the assumed geometry is a straight bus tangent to the ring.
# both guides have the same cross-section.
# a rib keeps its slab across the gap.
# the drop bus is on the opposite side with a larger gap.
# gap means the closest edge separation.
# method A — `physics_coupling_from_field_overlap` uses isolated straight and bent mode fields.
# it rotates the ring fields into the bus frame, integrates their overlaps, and advances the two field amplitudes with P c' = -j K c.
# P accounts for non-orthogonal fields.
# the output includes a power-conservation check.
# method B — `physics_integrated_supermode_coupling` integrates coupling inferred from even and odd modes of parallel guides.
# it includes curved separation and phase mismatch.
# method C — `coupler_validation.validation_meep2d_coupling` compares both with full-wave Meep on the same reduced 2-D effective-index geometry.
# solver lengths use um.
# saved gaps and wavelength derivatives use nm.
# run `python -m mrm.params.extraction.coupling` through `tools/memguard.py --heavy`.
# `--quick` uses a temporary directory unless `--out` is supplied.
# see docs/reference/ARCHITECTURE.md for artifact formats.
from __future__ import annotations

import argparse
import json
import math
import tempfile
import time
from operator import itemgetter
from pathlib import Path

import numpy as np

from mrm.params.extraction import common, coupler_fields, coupler_validation
from mrm.params.extraction import modes
from mrm.units import T0_K

SCHEMA = "coupling/1"           # schema of coupling_<xsec>.json

# Design targets of the couplers (LIGHTMATTER_2025 read-offs and the Q and drop-coupling decisions - saved in the sidecar) Loaded Q - 3500 (talk) and 3900-4200 (talk linewidth).
# both come through the textbook and are not re-checked (docs/research/01_LIGHTMATTER_PUBLIC.md, '2.2 Spectral and optical').
Q_L_NOMINAL, Q_L_RANGE = 3850.0, (3500.0, 4200.0)          # loaded Q - nominal and range
Q_I_NOMINAL, Q_I_RANGE = 7700.0, (7000.0, 8400.0)          # intrinsic Q - about 2 Q_L at near-critical coupling
NOTCH_DB_NOMINAL = 27.9                                     # LIGHTMATTER_2025 notch depth at 0 V heater, dB (read-off)
# drop coupling kappa_d/kappa (decay-rate ratio) - the prior (0.4 % to about 18 %) and its rounded log-centre
KD_OVER_K_NOMINAL, KD_OVER_K_PRIOR = 0.03, (0.004, 0.18)


# gap (nm) at which kappa2(gap) = target, by PCHIP interpolation of ln kappa2 (which decreases with the gap).
# a target outside the table gives None.
# with extrapolate=True it is reached log-linearly from the two end points
# instead (ln K^2 is linear in the gap far from the guides).
# the caller flags it.
def _helper_interp_gap_for_k2(
    gaps: np.ndarray | list[float],  # gaps = d (nm) - sampled guide separations - type float array or list of length equal to the coupling table
    k2: np.ndarray | list[float],  # k2 = K_squared (1) - fraction of optical power coupled at each gap - type float array or list of length equal to the gap table
    target: float,  # target = K_target_squared (1) - desired positive coupled power fraction - type float scalar
    *,
    extrapolate: bool = False,  # extrapolate = extend (1) - allow a gap outside the sampled interval - type bool scalar
) -> float | None:  # return = d_target (nm) - gap at the requested coupling or None when extrapolation is disabled outside the table - type float scalar or None
    # evanescent coupling falls approximately exponentially with gap, so interpolate its logarithm.
    ln_k2 = np.log(np.asarray(k2))
    gaps_nm = np.asarray(gaps, float)
    ln_target = math.log(target)
    # a target beyond either endpoint requires a continuation of the sampled coupling curve.
    if not (ln_k2.min() <= ln_target <= ln_k2.max()):
        # the table alone supplies no gap for this target.
        if not extrapolate:
            return None
        # sort by physical separation to select the appropriate end slope.
        by_gap = np.argsort(gaps_nm)
        gaps_sorted, ln_sorted = gaps_nm[by_gap], ln_k2[by_gap]
        # weaker coupling than the widest measured gap requires extrapolating at that wide end.
        if ln_target < ln_sorted[-1]:
            # fit a straight line in log coupling through the two widest measured gaps.
            d_log_power_coupling_d_gap_per_nm = (ln_sorted[-1] - ln_sorted[-2]) / (
                gaps_sorted[-1] - gaps_sorted[-2]
            )
            # divide the difference in log coupling by its slope to obtain the extra separation in nm.
            return float(gaps_sorted[-1] + (ln_target - ln_sorted[-1]) / d_log_power_coupling_d_gap_per_nm)
        # stronger coupling than measured uses the narrow-gap slope of log power coupling.
        d_log_power_coupling_d_gap_per_nm = (ln_sorted[1] - ln_sorted[0]) / (gaps_sorted[1] - gaps_sorted[0])
        # add the signed gap adjustment to the narrowest sample to reach the requested coupling.
        return float(gaps_sorted[0] + (ln_target - ln_sorted[0]) / d_log_power_coupling_d_gap_per_nm)
    # the inverse interpolant requires strictly increasing log coupling as its independent variable.
    order = np.argsort(ln_k2)
    from scipy.interpolate import PchipInterpolator

    # a shape-preserving cubic passes through the measured gaps without adding artificial turning points.
    f = PchipInterpolator(ln_k2[order], gaps_nm[order])
    return float(f(ln_target))


# per-pass power coupling for a decay-rate Q — K2 = 1 - exp(-omega T_rt / Q), with T_rt = 1/FSR.
# the ring loses the fraction K2 of its energy per round trip T_rt to this channel, and the energy decays as exp(-omega t / Q).
def physics_power_coupling_for_q(
    q: float,  # q = Q_e (1) - decay-rate quality factor of this channel - type float scalar
    lam_um: float,  # lam_um = lambda (um) - wavelength - type float scalar
    fsr_hz: float,  # fsr_hz = FSR (Hz) - free spectral range, the inverse round-trip time - type float scalar
) -> float:  # return = K2 (1) - fraction of the ring energy coupled to this channel per round trip - type float scalar
    # f = c / lambda is the optical frequency in Hz, with lambda converted from um to m.
    freq_hz = common.C0 / (lam_um * 1e-6)
    # K2 = 1 - exp(-2 pi f T_rt / Q) with T_rt = 1 / FSR.
    return float(-math.expm1(-2 * math.pi * freq_hz / fsr_hz / q))


# the design gaps (nm) from the gap table `gaps`, `k2` at lam_um (um) and the FSR (Hz).
# `critical` — the through gap for critical coupling at the nominal Q_i, with the nominal drop coupling.
# `under` and `over` — the two through gaps that give the nominal notch depth at Q_L (nominal and range).
# the two branches mirror each other — kappa_i' + kappa_e = kappa and |kappa_i' - kappa_e| = r kappa, with kappa_i' = kappa_i + kappa_d and r the field amplitude of the notch.
# `drop` — the drop gaps for the low, nominal and high kappa_d/kappa of the prior.
# a target outside the gap table is extrapolated log-linearly and flagged `extrapolated`.
def solver_design_gaps(
    gaps: list[float],  # gaps = d (nm) - gap table - type list of float, same length as k2
    k2: list[float],  # k2 = K_squared (1) - power coupling at each gap - type list of float, same length as gaps
    lam_um: float,  # lam_um = lambda (um) - design wavelength - type float scalar
    fsr_hz: float,  # fsr_hz = FSR (Hz) - design free spectral range - type float scalar
) -> dict:  # return = design (mixed units) - targets and the critical, under, over and drop gap records in nm - type dict
    # record the design targets, with the FSR converted to THz.
    out = {"targets": {"q_loaded_nominal": Q_L_NOMINAL, "q_loaded_range": Q_L_RANGE, "q_i_nominal": Q_I_NOMINAL,
                       "q_i_range": Q_I_RANGE, "notch_db_nominal": NOTCH_DB_NOMINAL,
                       "kappa_d_over_kappa_nominal": KD_OVER_K_NOMINAL, "kappa_d_over_kappa_prior": KD_OVER_K_PRIOR,
                       "fsr_thz": fsr_hz / 1e12}}
    # critical coupling at the nominal Q_i and drop - kappa_e = kappa_i + kappa_d, Q_L = 1/(1/Qi + 1/Qe + 1/Qd)
    # with kappa_d = x kappa - 1/Qd = x/Q_L and 1/Qe = 1/Qi + x/Q_L  ->  1/Q_L = 2/Qi + 2x/Q_L
    kd_over_k = KD_OVER_K_NOMINAL
    ql_crit = Q_I_NOMINAL * (1 - 2 * kd_over_k) / 2.0
    qe_crit = 1.0 / (1.0 / Q_I_NOMINAL + kd_over_k / ql_crit)
    out["critical"] = {**_solver_gap_for_q(qe_crit, gaps, k2, lam_um, fsr_hz),"q_loaded": ql_crit, "q_i": Q_I_NOMINAL, "kappa_d_over_kappa": kd_over_k}
    # mirror branches at the nominal Q_L and notch depth - kappa_i' + kappa_e = kappa, |kappa_i' - kappa_e| = r kappa
    notch_amp = 10 ** (-NOTCH_DB_NOMINAL / 20.0)
    for name, sgn in (("under", -1), ("over", +1)):  # under-coupling has kappa_e < kappa_i' and over-coupling kappa_e > kappa_i'.
        rows = []
        for ql in (Q_L_RANGE[0], Q_L_NOMINAL, Q_L_RANGE[1]):  # evaluate the low, nominal and high loaded Q.
            # kappa_e = kappa (1 + sgn r) / 2 gives Q_e = 2 Q_L / (1 + sgn r).
            qe = 2 * ql / (1 + sgn * notch_amp)
            qi_eff = 2 * ql / (1 - sgn * notch_amp)           # Q of kappa_i + kappa_d
            # kappa_d = x kappa gives Q_d = Q_L / x, and 1/Q_i = 1/Q_i' - 1/Q_d.
            qd = ql / kd_over_k
            qi = 1.0 / (1.0 / qi_eff - 1.0 / qd)
            rows.append({**_solver_gap_for_q(qe, gaps, k2, lam_um, fsr_hz),"q_loaded": ql, "q_i_implied": qi, "notch_db": NOTCH_DB_NOMINAL})
        out[name] = {"nominal": rows[1], "q_loaded_range": [rows[0], rows[2]]}
    # drop gaps for the prior
    out["drop"] = {}
    for label, kd_case in (("low", KD_OVER_K_PRIOR[0]), ("nominal", KD_OVER_K_NOMINAL), ("high", KD_OVER_K_PRIOR[1])):  # Q_d = Q_L / x at the critical Q_L for each prior ratio x.
        qd = ql_crit / kd_case
        out["drop"][label] = {**_solver_gap_for_q(qd, gaps, k2, lam_um, fsr_hz), "kappa_d_over_kappa": kd_case, "q_d": qd}
    return out


# the gap whose per-pass coupling gives the decay-rate Q qe.
def _solver_gap_for_q(
    qe: float,  # qe = Q_e (1) - decay-rate quality factor of the channel - type float scalar
    gaps: list[float],  # gaps = d (nm) - gap table - type list of float, same length as k2_tab
    k2_tab: list[float],  # k2_tab = K_squared (1) - power coupling at each gap - type list of float, same length as gaps
    lam_um: float,  # lam_um = lambda (um) - design wavelength - type float scalar
    fsr_hz: float,  # fsr_hz = FSR (Hz) - design free spectral range - type float scalar
) -> dict:  # return = gap (mixed units) - q_e, kappa2 and gap_nm, flagged extrapolated outside the table - type dict
    k2_target = physics_power_coupling_for_q(qe, lam_um, fsr_hz)
    g = _helper_interp_gap_for_k2(gaps, k2_tab, k2_target)
    if g is not None:  # a target inside the gap table has an interpolated gap.
        return {"q_e": qe, "kappa2": k2_target, "gap_nm": g}
    # outside the table the gap is extrapolated log-linearly and flagged.
    return {"q_e": qe, "kappa2": k2_target, "gap_nm": _helper_interp_gap_for_k2(gaps, k2_tab, k2_target, extrapolate=True),
            "extrapolated": True}


# the driver


# return ring radius in um and a record of its source.
# look for a modes artifact in the output directory, then the committed data.
# if neither exists, solve a coarse model for the design FSR.
def io_load_r_ref(
    xs: common.XSec,  # xs = cross-section (mixed units) - cross-section whose ring radius is needed - type common.XSec
    out_dir: Path,  # out_dir = output directory (1) - first directory searched for the modes artefact - type Path
) -> tuple[
    float,  # return[0] = R (um) - ring reference radius - type float scalar
    dict,  # return[1] = source (mixed units) - artefact name, hash, n_g and FSR, or the computed radius record - type dict
]:
    for directory in (out_dir, common.DATA_DIR):  # search the output directory first, then the committed data.
        path = Path(directory) / f"modes_{xs.name}.json"
        # a saved modes artefact supplies r_ref and its provenance.
        if path.exists():
            data = json.loads(path.read_text())
            return (  # the first artefact found sets the radius, so the search stops here.
                float(data["r_ref_um"]),
                {"source": str(path.name), "sha256": common.io_sha256_file(path),
                 "n_g": data["n_g"],
                 "fsr_thz": data.get("fsr_thz")},
            )
    extractor = modes.Extractor(xs, modes.Settings(mesh_scale=3.0))
    radius_result = modes.solver_reference_radius(extractor)
    return (
        float(radius_result["r_ref_um"]),
        {"source": "computed here (no modes artefact)", "r_ref": radius_result},
    )


# save one cross-section's coupling data and sidecar, then return the data.
# load the ring radius.
# compute K^2 versus gap and choose through and drop gaps.
# check numerical convergence at the through gap, then tabulate wavelength and gap dependence.
# record logarithmic derivatives and self-coupling phase.
# optional checks compare method B and a shared 2-D full-wave model.
# geometry derivatives hold gaps and radius fixed.
# they do not include the gap closure that a physical width change can also cause.
def io_extract_coupling(
    xs: common.XSec,  # xs = cross-section (mixed units) - ring and bus cross-section - type common.XSec
    st: coupler_fields.CmtSettings,  # st = settings (mixed units) - grids, tables and optional checks of the extraction - type coupler_fields.CmtSettings
    out_dir: Path,  # out_dir = output directory (1) - directory that receives the artefact and sidecar - type Path
) -> dict:  # return = coupling (mixed units) - saved coupling artefact data - type dict
    started = time.time()
    R, r_ref_source = io_load_r_ref(xs, out_dir)
    fsr_hz = common.FSR_DESIGN_HZ
    lam0_um = xs.lam0_um
    common.io_log_progress(f"=== coupling {xs.name}: r_ref = {R:.4f} um")
    # sample the bus and ring fields at lambda0 and keep their grid power checks.
    model = coupler_fields.CouplerModel(xs, R, st)
    bus, ring, g = model.cache_sampled_fields(lam0_um)
    sampling = {"bus_power_on_grid": bus.power_grid, "ring_power_on_grid": ring.power_grid,
                "n_eff_bus": complex(bus.n_eff), "n_eff_ring_bent": complex(ring.n_eff)}
    common.io_log_progress(f"  sampling check: bus {bus.power_grid:.5f} ring {ring.power_grid:.5f}")
    # K^2(gap) at lambda0 (method A)
    rows_a = []
    for gp in st.gaps_nm:  # method A at each gap of the table.
        a = model.physics_overlap_coupling(lam0_um, gp)
        rows_a.append(a)
        common.io_log_progress(f"  A gap {gp}: K2 {a['kappa2']:.5f} t2 {a['t2']:.5f} P_out/P_in {a['power_out_over_in']:.5f} "
                   f"arg t_ring {np.angle(a['t_ring']):.4f}")
    # choose the through and drop gaps from the K^2 table at lambda0.
    gaps = [r["gap_nm"] for r in rows_a]
    k2 = [r["kappa2"] for r in rows_a]
    design = solver_design_gaps(gaps, k2, lam0_um, fsr_hz)
    gap_through_nm = design["critical"]["gap_nm"]
    gap_drop_nm = design["drop"]["nominal"]["gap_nm"]
    common.io_log_progress(f"  design: through {gap_through_nm} nm, drop {gap_drop_nm} nm")
    # convergence of method A at the through gap - grid (dx, du) and dz
    conv = []
    if not st.quick:
        # overlap grid levels (dx, du, dz) in um, ending with the production steps and a halved dz.
        grid_levels = [(0.01, 0.005, 0.04), (0.0075, 0.00375, 0.03), (0.005, 0.0025, 0.04),
                       (st.dx_um, st.du_um, st.dz_um), (st.dx_um, st.du_um, st.dz_um / 2)]
        grid_levels = [lv for i, lv in enumerate(grid_levels) if lv not in grid_levels[:i]]   # default - 4 rows
        for dx, du, dz in grid_levels:  # rerun method A at the through gap on each grid level with the same modes.
            st2 = coupler_fields.CmtSettings(**{**st.__dict__, "dx_um": dx, "du_um": du, "dz_um": dz})
            grid_model = coupler_fields.CouplerModel(xs, R, st2)
            grid_model.ex = model.ex
            a = grid_model.physics_overlap_coupling(lam0_um, gap_through_nm)
            conv.append({"dx_um": dx, "du_um": du, "dz_um": dz, "kappa2": a["kappa2"],
                         "power_out_over_in": a["power_out_over_in"]})
            common.io_log_progress(f"  conv {conv[-1]}")
        # FEM mesh convergence of the coupling (the mode fields) - scales 2.0 and 1.0 about the default production scale 1.5 - about another production scale (e.g. --mesh-scale 1.0 under the 6 GB cap), its neighbouring levels
        fem_levels = (2.0, 1.0) if st.mesh_scale == 1.5 else tuple(
            sc for sc in (2.0, 1.5, 1.0, 0.7071) if sc != st.mesh_scale and sc >= st.mesh_scale / 1.5)
        for sc in fem_levels:  # rerun method A at the through gap with each FEM mesh scale.
            st3 = coupler_fields.CmtSettings(**{**st.__dict__, "mesh_scale": sc})
            mesh_model = coupler_fields.CouplerModel(xs, R, st3)
            a = mesh_model.physics_overlap_coupling(lam0_um, gap_through_nm)
            conv.append({"mesh_scale": sc, "kappa2": a["kappa2"]})
            common.io_log_progress(f"  conv mesh {conv[-1]}")
    # kappa2(lambda, gap) table and dispersion
    lam_tab = [l * 1e-3 for l in st.lam_table_nm]
    if lam0_um * 1e3 not in st.lam_table_nm:  # add lambda0 when the wavelength table omits it.
        lam_tab = sorted(lam_tab + [lam0_um])
    # the gap table adds both design gaps, rounded to 0.1 nm, when both exist.
    table_gaps = sorted(set(list(st.gaps_nm) + [round(gap_through_nm, 1), round(gap_drop_nm, 1)]
                            if gap_through_nm and gap_drop_nm else st.gaps_nm))
    table = []
    for lam in lam_tab:  # K^2 at every table gap for each wavelength.
        row = [model.physics_overlap_coupling(lam, gp)["kappa2"] for gp in table_gaps]
        table.append(row)
        common.io_log_progress(f"  table lambda {lam * 1e3:.1f}: {[round(v, 5) for v in row]}")  # log the row with lambda in nm.
    table = np.array(table)
    # evaluate the through and drop couplers at their design gaps.
    through = _physics_coupler_block(model, st, lam0_um, fsr_hz, gap_through_nm, "through")
    drop = _physics_coupler_block(model, st, lam0_um, fsr_hz, gap_drop_nm, "drop")
    # assemble the artefact with wavelengths in nm and the FSR in THz.
    result = {"schema": SCHEMA, "xsec": xs.packing_artefact_record(), "r_ref_um": R, "lambda0_nm": lam0_um * 1e3,
           "t_ref_c": common.T_REF_C,
           "fsr_design_thz": fsr_hz / 1e12,
           "geometry": {"bus": "straight, same cross-section as the ring (assumed)", "slab_in_gap": xs.validation_is_rib,
                        "gap_definition": "edge-to-edge at the closest point (rib widths at mid-height)"},
           "through": through, "drop": drop, "design": design,
           "kappa2_table": {"lambda_nm": [l * 1e3 for l in lam_tab], "gap_nm": list(map(float, table_gaps)),
                            "kappa2": table.tolist(), "method": "A (overlap CMT with exact bent fields)"},
           "kappa2_vs_gap_lambda0": {"gap_nm": gaps, "kappa2": k2,
                                     "t2": [r["t2"] for r in rows_a],
                                     "power_out_over_in": [r["power_out_over_in"] for r in rows_a],
                                     "coupler_phase_rad": [float(-np.angle(r["t_ring"])) for r in rows_a]}}
    # method B at lambda0 (and +-dlam for the dispersion)
    if st.method_b:
        kappa_b = {}
        gaps_b_nm = sorted(set([60, 100, 150, 200, 250, 300, 400, 500]))
        for lam in (lam0_um - st.dlam_nm * 1e-3, lam0_um, lam0_um + st.dlam_nm * 1e-3):  # supermode tables at lambda0 and lambda0 +- dlam, gaps in um.
            kappa_b[lam] = coupler_fields.physics_coupling_from_supermodes(model.ex, xs, lam, model.t_k, [g_ * 1e-3 for g_ in gaps_b_nm], st.mesh_scale)
        at_gaps = {}
        for gp in (gap_through_nm, gap_drop_nm):  # method B at the through and drop gaps.
            # a missing design gap has no method B value.
            if gp is None:
                continue
            # integrate method B at this gap for each wavelength, with widths and gaps in um.
            vals = {lam: coupler_fields.physics_integrated_supermode_coupling(kappa_b[lam], R, xs.width_nm * 1e-3, gp * 1e-3, _physics_bus_index(model.ex, lam),
                                       _physics_ring_index(model.ex, lam, R), lam)
                    for lam in kappa_b}
            lams = sorted(vals)
            at_gaps[f"{gp:.1f}"] = {
                "kappa2": vals[lam0_um]["kappa2"],
                "kappa2_no_phase_mismatch": vals[lam0_um]["kappa2_no_mismatch"],
                "kappa2_outer_edge_phase_ref": coupler_fields.physics_integrated_supermode_coupling(kappa_b[lam0_um], R, xs.width_nm * 1e-3, gp * 1e-3,
                                                             _physics_bus_index(model.ex, lam0_um), _physics_ring_index(model.ex, lam0_um, R), lam0_um,
                                                             phase_ref="outer_edge")["kappa2"],
                "dln_kappa2_dlambda_per_nm": (math.log(vals[lams[2]]["kappa2"]) - math.log(vals[lams[0]]["kappa2"]))
                                             / (2 * st.dlam_nm),
                "method_A_kappa2": model.physics_overlap_coupling(lam0_um, gp)["kappa2"]}
        # key the supermode tables by wavelength in nm.
        result["method_B"] = {"supermode_kappa": {f"{l * 1e3:.1f}": v for l, v in kappa_b.items()},
                           "at_design_gaps": at_gaps}
    # 2-D full-wave validation of the CMT methods (one effective-index model per film)
    if st.meep2d and not st.quick and xs.name in ("rib160", "strip400x200"):
        n1, n2 = coupler_validation.physics_effective_index_model_indices(xs, lam0_um, model.t_k)
        gaps2 = list(coupler_validation.MEEP2D_GAPS_UM[xs.name])
        meep_pre = None
        # stored rows from --meep2d-only are reused when their parameters match.
        if st.meep2d_json and Path(st.meep2d_json).exists():
            allrows = json.loads(Path(st.meep2d_json).read_text()).get(xs.name, [])
            # match R within 0.2 %, the 2-D indices within 1e-9 and the width within 1e-12 um.
            ok = [r for r in allrows if "params" in r and abs(r["params"]["R"] / R - 1) < 2e-3
                  and abs(r["params"]["n1"] - n1) < 1e-9 and abs(r["params"]["n2"] - n2) < 1e-9
                  and abs(r["params"]["w"] - xs.width_nm * 1e-3) < 1e-12]
            if ok:  # matching rows replace new Meep runs.
                meep_pre = ok
                common.io_log_progress(f"  using {len(ok)} precomputed Meep 2-D runs from {st.meep2d_json}")
        try:  # a failed 2-D validation is recorded as an error and the extraction continues.
            val2d = coupler_validation.validation_meep2d_coupling(st, n1=n1, n2=n2, w=xs.width_nm * 1e-3, R=R, lam=lam0_um, gaps_um=gaps2,
                                      resolutions=st.meep_res, meep_rows=meep_pre)
            if meep_pre is not None:  # record the file and hash of the reused Meep rows.
                val2d["meep_source"] = {"file": str(st.meep2d_json),
                                        "sha256": common.io_sha256_file(Path(st.meep2d_json)),
                                        "note": "same parameters (R within 0.2 %); produced by --meep2d-only"}
            # summary - Meep value = mean of the two finest resolutions, uncertainty = their half difference
            summary = []
            for gp in sorted(set(r["gap_nm"] for r in val2d["A"])):  # compare methods A and B with Meep at each gap.
                mm = sorted([r for r in val2d["meep"] if r.get("gap_nm") == gp and "kappa2" in r],
                            key=itemgetter("res"))
                a_k2 = next(r["kappa2"] for r in val2d["A"] if r["gap_nm"] == gp)
                b_k2 = next(r["kappa2"] for r in val2d["B"] if r["gap_nm"] == gp)
                if len(mm) >= 2:  # the mean and uncertainty need the two finest resolutions.
                    meep_mean = 0.5 * (mm[-1]["kappa2"] + mm[-2]["kappa2"])
                    meep_unc = 0.5 * abs(mm[-1]["kappa2"] - mm[-2]["kappa2"])
                    summary.append({"gap_nm": gp, "meep_kappa2": meep_mean, "meep_uncertainty": meep_unc,
                                    "A_kappa2": a_k2, "B_kappa2": b_k2,
                                    "A_over_meep": a_k2 / meep_mean, "B_over_meep": b_k2 / meep_mean})
            val2d["summary"] = summary
            result["validation_2d"] = val2d
        except Exception as e:  # keep at most 400 characters of the error in the artefact.
            result["validation_2d"] = {"error": repr(e)[:400]}
    # Jacobian of ln K^2 (through, drop) w.r.t.
    # geometry at fixed gaps and radius
    if st.jac and gap_through_nm and gap_drop_nm:
        # width and film steps in nm, plus a slab step for a rib.
        steps = (("width_nm", 10.0), ("film_nm", 5.0)) + ((("slab_nm", 10.0),) if xs.validation_is_rib else ())
        d, jac_through, jac_drop = [], [], []
        evals = {}
        for name, stp in steps:  # central differences in each geometry parameter at fixed gaps and radius.
            v = {}
            for sgn in (+1, -1):  # solve with the parameter stepped up and down.
                xs2 = xs.assembly_modified_section(**{name: getattr(xs, name) + sgn * stp})
                v[sgn] = (model.physics_overlap_coupling(lam0_um, gap_through_nm, xs2)["kappa2"],
                          model.physics_overlap_coupling(lam0_um, gap_drop_nm, xs2)["kappa2"])
            d.append(name)
            # d ln K^2 / d parameter per nm at the through and drop gaps.
            jac_through.append((math.log(v[1][0]) - math.log(v[-1][0])) / (2 * stp))
            jac_drop.append((math.log(v[1][1]) - math.log(v[-1][1])) / (2 * stp))
            evals[name] = {"step_nm": stp, "plus": v[1], "minus": v[-1]}
            common.io_log_progress(f"  jac {name}: through {jac_through[-1]:.4f} drop {jac_drop[-1]:.4f} per nm")
        # each gap derivative enters only its own output, taken from the coupler blocks.
        d += ["gap_through_nm", "gap_drop_nm"]
        jac_through += [through["dln_kappa2_dgap_per_nm"], 0.0]
        jac_drop += [0.0, drop["dln_kappa2_dgap_per_nm"]]
        result["jacobian"] = {"d": d,
                           "of": {"ln_kappa2_through_per_nm": jac_through, "ln_kappa2_drop_per_nm": jac_drop},
                           "evaluations": evals,
                           "note": "partial derivatives at fixed edge-to-edge gaps and fixed r_ref; a lithographic "
                                   "width bias delta also closes each gap by delta: total = d/dw - d/dgap"}
    # the sidecar records inputs, mesh, validation, assumptions and the runtime in s.
    side = {"schema": SCHEMA, "xsec": xs.name,
            "inputs": {"geometry": common.packing_geometry_input(xs), "r_ref": r_ref_source,
                       "materials": common.packing_materials_input(),
                       "film_nm": xs.film_nm, "settings": dict(st.__dict__),
                       "targets": design["targets"]},
            "mesh": {"fem": common.MeshSpec(scale=st.mesh_scale).packing_artefact_record(), "overlap_grid_dx_um": st.dx_um,
                     "ring_u_grid_um": st.du_um, "dz_um": st.dz_um},
            "validation": {"sampling": sampling, "convergence_at_through_gap": conv,
                           "power_conservation_range": [min(r["power_out_over_in"] for r in rows_a),
                                                        max(r["power_out_over_in"] for r in rows_a)],
                           "method_B": result.get("method_B", {}).get("at_design_gaps"),
                           "validation_2d": result.get("validation_2d")},
            "assumptions": {"bus": "straight bus of the ring's cross-section; slab continuous through the gap (rib)",
                            "drop": "drop bus identical to the through bus, on the opposite side",
                            "smoke_comparison": "femwell smoke (05 C2, strip 400x200, g0 200 nm, point coupler "
                                                "without phase mismatch) gave d ln K^2/d lambda 1.3-1.5 %/nm"},
            "runtime_s": round(time.time() - started, 1)}
    common.io_write_artefact(f"coupling_{xs.name}", result, side, out_dir=out_dir)
    common.io_log_progress(f"wrote coupling_{xs.name} ({time.time() - started:.0f} s)")
    return result


# one coupler at gap_nm (nm) — K^2 and t^2 per pass, d ln K^2 / d lambda (two steps), d ln K^2 / d gap (+-5 nm), the phases, and the coupling Q (Q_e = omega T_rt / -ln(1 - K^2)).
def _physics_coupler_block(
    model: coupler_fields.CouplerModel,  # model = model (mixed units) - coupler field cache at the reference radius - type coupler_fields.CouplerModel
    st: coupler_fields.CmtSettings,  # st = settings (mixed units) - wavelength step dlam_nm of the extraction - type coupler_fields.CmtSettings
    lam0_um: float,  # lam0_um = lambda0 (um) - design wavelength - type float scalar
    fsr_hz: float,  # fsr_hz = FSR (Hz) - design free spectral range - type float scalar
    gap_nm: float | None,  # gap_nm = g_0 (nm) - design gap, or None when the target lies outside the gap table - type float scalar or None
    label: str,  # label = label (1) - through or drop, used in the progress message - type str
) -> dict:  # return = block (mixed units) - per-pass K^2 and t^2, dispersion, gap slope, phases and coupling Q, or an error - type dict
    # a missing design gap has no coupler to evaluate.
    if gap_nm is None:
        return {"error": "target K^2 outside the computed gap range"}
    a0 = model.physics_overlap_coupling(lam0_um, gap_nm)
    h = st.dlam_nm * 1e-3  # h is the wavelength step converted from nm to um.
    ap, am = model.physics_overlap_coupling(lam0_um + h, gap_nm), model.physics_overlap_coupling(lam0_um - h, gap_nm)  # K^2 at lambda0 +- h.
    dlam = (math.log(ap["kappa2"]) - math.log(am["kappa2"])) / (2 * st.dlam_nm)  # central d ln K^2 / d lambda per nm over +-h.
    ap2, am2 = model.physics_overlap_coupling(lam0_um + h / 2, gap_nm), model.physics_overlap_coupling(lam0_um - h / 2, gap_nm)  # K^2 at lambda0 +- h/2.
    dlam2 = (math.log(ap2["kappa2"]) - math.log(am2["kappa2"])) / st.dlam_nm  # the same derivative over the half step.
    gp_, gm_ = model.physics_overlap_coupling(lam0_um, gap_nm + 5.0), model.physics_overlap_coupling(lam0_um, gap_nm - 5.0)  # K^2 at the gap +- 5 nm.
    dgap = (math.log(gp_["kappa2"]) - math.log(gm_["kappa2"])) / 10.0  # central d ln K^2 / d gap per nm over 10 nm.
    # Q_e = omega T_rt / -ln(1 - K^2), and the coupler phase is -arg(t_ring).
    block = {"gap_nm": gap_nm, "kappa2_per_pass": a0["kappa2"], "dln_kappa2_dlambda_per_nm": dlam,
             "dln_kappa2_dlambda_per_nm_half_step": dlam2, "dln_kappa2_dgap_per_nm": dgap,
             "coupler_phase_rad": float(-np.angle(a0["t_ring"])),
             "coupler_phase_definition": "ring-side self-coupling phase DELAY relative to the uncoupled bent guide "
                                         "over the same arc: -arg(t_ring) with fields exp(j(wt - beta z)); it adds "
                                         "to phi = 2 pi n_eff L / lambda (docs/how-to/RERUN-A-SOLVER-STUDY.md, psi)",
             "t_bus_phase_rad": float(np.angle(a0["t_bus"])),
             "kappa_phase_rad": float(np.angle(a0["kappa_bus_to_ring"])),
             "t2_per_pass": a0["t2"], "power_out_over_in": a0["power_out_over_in"],
             "first_order_kappa2": float(abs(a0["first_order_kappa"]) ** 2),
             "q_coupling": float(2 * math.pi * common.C0 / (lam0_um * 1e-6) / fsr_hz
                                 / (-math.log1p(-a0["kappa2"])))}
    common.io_log_progress(f"  {label}: {block}")
    # the block is this coupler's entry in the artefact.
    return block


# real effective index of the straight bus mode at lam (um), for method B.
def _physics_bus_index(
    ex: modes.Extractor,  # ex = extractor (mixed units) - mode extractor of the cross-section - type modes.Extractor
    lam: float,  # lam = lambda (um) - wavelength - type float scalar
) -> float:  # return = n_bus (1) - real part of the bus effective index - type float scalar
    # the extractor supplies the straight-guide mode, whose real n_eff is the bus index.
    return float(np.real(ex.solver_mode(lam=lam).n_eff))


# real effective index of the bent ring mode at lam (um) and radius R (um), for method B.
def _physics_ring_index(
    ex: modes.Extractor,  # ex = extractor (mixed units) - mode extractor of the cross-section - type modes.Extractor
    lam: float,  # lam = lambda (um) - wavelength - type float scalar
    R: float,  # R = R (um) - ring centreline radius - type float scalar
) -> float:  # return = n_ring (1) - real part of the bent-mode effective index - type float scalar
    # the extractor supplies the bent mode at radius R, whose real n_eff is the ring index.
    return float(np.real(ex.solver_mode(lam=lam, R=R).n_eff))


# CLI


# command line (see the module comments).
# returns the output directory (or the --meep2d-only file).
def io_coupling_command(
    argv: list[str] | None = None,  # argv = argv (1) - command-line arguments after the program name, or None for argparse to read sys.argv - type list of str or None
) -> Path:  # return = out_path (1) - output directory, or the --meep2d-only JSON file - type Path
    # declare the cross-section, output, Meep and grid options of the coupling extraction.
    parser = argparse.ArgumentParser(description='extract how much power passes between a ring and each bus waveguide.')
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--xsec", nargs="*", default=["rib160", "rib200", "strip400x200"])
    parser.add_argument("--out", default=None)
    parser.add_argument("--no-meep", action="store_true")
    # light modes run only the Meep 2-D validation or reuse its stored rows.
    parser.add_argument("--meep2d-only", default=None, metavar="JSON",
                        help="run only the (light) Meep 2-D validation runs and write them to JSON")
    parser.add_argument("--meep2d-json", default=None, help="precomputed Meep 2-D runs (from --meep2d-only)")
    parser.add_argument("--meep-res", nargs="*", type=int, default=None, help="Meep 2-D resolutions (px/um)")
    parser.add_argument("--mesh-scale", type=float, default=None,
                        help="FEM mesh scale of the isolated-mode solves (h_core = 10 nm x scale); default 1.5")
    # overlap grid and design-only options.
    parser.add_argument("--dx-nm", type=float, default=None,
                        help="overlap grid step (nm) of the bus and y grids; the ring u grid uses half of it. "
                             "Default 5; a third interface-aligned level is 2.5 (estimated peak ~4 GB: use the 6 GB "
                             "heavy cap)")
    parser.add_argument("--redesign", action="store_true",
                        help="recompute only the 'design' block of existing artefacts from their stored kappa2(gap)")
    args = parser.parse_args(argv)
    # --redesign recomputes only the design block of existing artefacts from their stored K^2(gap).
    if args.redesign:
        out_dir = Path(args.out) if args.out else common.DATA_DIR  # an explicit --out wins over the committed data.
        for name in args.xsec:  # redesign each requested cross-section in place.
            data, side = common.io_load_artefact(f"coupling_{name}", out_dir=out_dir)
            kg = data["kappa2_vs_gap_lambda0"]
            # the stored wavelength is in nm and the FSR in THz.
            data["design"] = solver_design_gaps(kg["gap_nm"], kg["kappa2"], data["lambda0_nm"] * 1e-3,
                                         data["fsr_design_thz"] * 1e12)
            side.setdefault("history", []).append({
                "redesign_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "note": "design block recomputed from kappa2_vs_gap_lambda0 (log-linear extrapolation beyond the gap "
                        "table)"})
            # drop the stale hash - io_write_artefact records the hash of the new data.
            side.pop("sha256", None)
            common.io_write_artefact(f"coupling_{name}", data, side, out_dir=out_dir)
            common.io_log_progress(f"redesigned coupling_{name}")
        # the redesigned artefacts are the only output of this mode.
        return out_dir
    st = coupler_fields.CmtSettings.assembly_quick_settings() if args.quick else coupler_fields.CmtSettings()  # --quick selects the short study.
    if args.no_meep:  # --no-meep skips the 2-D Meep validation.
        st.meep2d = False
    st.meep2d_json = args.meep2d_json
    if args.meep_res:  # explicit Meep resolutions replace the defaults.
        st.meep_res = tuple(args.meep_res)
    if args.mesh_scale is not None:  # an explicit FEM mesh scale replaces the default.
        st.mesh_scale = args.mesh_scale
    if args.dx_nm is not None:  # the bus and y grids use dx and the ring u grid half of it, converted from nm to um.
        st.dx_um, st.du_um = args.dx_nm * 1e-3, args.dx_nm * 0.5e-3
    # --meep2d-only runs only the light Meep 2-D validation runs and writes them to JSON.
    if args.meep2d_only:
        out = {}
        for name in args.xsec:  # the 2-D validation covers rib160 and strip400x200 only.
            if name not in ("rib160", "strip400x200"):
                continue
            xs = common.XSECS[name]
            R, _ = io_load_r_ref(xs, Path(args.out) if args.out else common.DATA_DIR)  # an explicit --out is searched before the committed data.
            # model indices at the reference temperature converted from C to K.
            n1, n2 = coupler_validation.physics_effective_index_model_indices(xs, xs.lam0_um, common.T_REF_C + T0_K)
            out[name] = coupler_validation.physics_meep2d_coupling(n1=n1, n2=n2, w=xs.width_nm * 1e-3, R=R, lam=xs.lam0_um,
                                    gaps_um=coupler_validation.MEEP2D_GAPS_UM[name], resolutions=st.meep_res)
            Path(args.meep2d_only).write_text(json.dumps(common._helper_jsonable(out), indent=1))
        # the JSON rows are the only output of this mode.
        return Path(args.meep2d_only)
    # --out wins, --quick uses a new temporary directory, and a full run replaces the committed artefacts.
    out_dir = Path(args.out) if args.out else (Path(tempfile.mkdtemp(prefix="mrm_coupling_quick_")) if args.quick
                                               else common.DATA_DIR)
    common.io_log_progress(f"output -> {out_dir}")
    for name in args.xsec:  # extract and save each requested cross-section.
        io_extract_coupling(common.XSECS[name], st, out_dir)
    return out_dir


if __name__ == "__main__":
    io_coupling_command()
