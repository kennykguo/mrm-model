# Connect model consistency checks with their test locations and predictions.
from __future__ import annotations

import ast
import re
from typing import Any, Mapping

import numpy as np

from mrm.validation.reporting.definitions import (
    CLOSURE_ROWS,
    REPO,
)
from mrm.validation.reporting.formatting import (
    _helper_fmt_num,
    _helper_fmt_value,
    _helper_md_cell,
)


# section 2 - closure and conflict table
# find closure-anchor links in xfail reasons.
# return test ids grouped by anchor.
def _io_closure_tests() -> dict[str, list[str]]:
    found: dict[str, list[str]] = {}
    anchor_pattern = re.compile(r"VALIDATION\.md#closure-([a-z0-9-]+)")

    # read (reason, strict) from an xfail decorator call.
    # return None for other expressions.
    def helper_xfail_reason(dec) -> tuple[
        str,
        bool,
    ] | None:
        if not isinstance(dec, ast.Call):
            return None
        fn = dec.func
        name = fn.attr if isinstance(fn, ast.Attribute) else (fn.id if isinstance(fn, ast.Name) else None)
        if name != "xfail":
            return None
        kw = {k.arg: k.value for k in dec.keywords if k.arg}
        reason_node = kw.get("reason")
        reason = (reason_node.value if isinstance(reason_node, ast.Constant) and isinstance(reason_node.value, str)
                  else None)
        strict = kw.get("strict")
        return (reason, isinstance(strict, ast.Constant) and strict.value is True) if reason else None

    # inspect decorators so an anchor string inside a test body does not count as a closure test.
    # only xfail(reason=...) on a test function establishes the link.
    for test_path in sorted((REPO / "tests").rglob("test_*.py")):
        text = test_path.read_text(errors="replace")
        if "xfail" not in text or "closure-" not in text:
            continue
        try:
            tree = ast.parse(text)
        except SyntaxError:
            continue
        for node in ast.walk(tree):
            if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) or not node.name.startswith("test"):
                continue
            for dec in node.decorator_list:
                xfail = helper_xfail_reason(dec)
                if not xfail:
                    continue
                reason, strict = xfail
                for m in anchor_pattern.finditer(reason):
                    found.setdefault(m.group(1), []).append(
                        f"`{test_path.relative_to(REPO).as_posix()}::{node.name}`" + ("" if strict else " (not strict)"))
    return found


# describe nominal thermal coupling for the closure-crosstalk-dynamics row.
# for the interim model, report heater 1 to ring 0 DC gain as a share of heater 0 to ring 0 gain.
# report the residue-weighted mean time constant in ms and the far-site floor.
# `stack_hypothesis` is the nominal choice for the thermal.stack uncertainty entry.
def _helper_crosstalk_model(
    cfg,
    derived,
    stack_hypothesis,
) -> str:
    system = getattr(getattr(derived.params, "thermal", None), "system", None)
    if system is None or system.n_rings < 2:
        return "no ring-to-ring path in this preset"
    if system.meta.get("model") != "interim":
        return "the FEM ROM's own cross residues (fidelity.thermal_model rom)"
    ring0_obs, heater0_src, heater1_src = system.ring_obs[0], system.heater_src[0], system.heater_src[1]
    self_lags = np.flatnonzero((system.lag_obs == ring0_obs) & (system.lag_src == heater0_src))
    cross_lags = np.flatnonzero((system.lag_obs == ring0_obs) & (system.lag_src == heater1_src))
    z_self_k_per_w = float(system.res_k_per_w[0, self_lags].sum())      # DC gain heater 0 -> ring 0 (world 0)
    frac = float(system.res_k_per_w[0, cross_lags].sum()) / z_self_k_per_w
    tau_s = (float(system.res_k_per_w[0, cross_lags] @ system.taus_s[0, cross_lags])
             / float(system.res_k_per_w[0, cross_lags].sum()))
    pitch_um = float(derived.params.layout.ring_distance_m[0, 1]) * 1e6
    floor = cfg.leaves.get("ring.thermal.site_floor_frac")
    floor_txt = f"; far-site floor {_helper_fmt_num(100 * floor.value)} % of Z_heater->ring" if floor is not None else ""
    return (f"interim, stack hypothesis {stack_hypothesis}: ring 1 -> ring 0 at {_helper_fmt_num(pitch_um)} um: "
            f"{_helper_fmt_num(100 * frac)} % with "
            f"a {_helper_fmt_num(tau_s * 1e3)} ms pole (heat-source-to-victim distance law){floor_txt}; corner "
            f"g26_tec_package: the FEM-like numbers")


# build the preset's model cell for each conflict in `CLOSURE_ROWS`.
# `derived` is `derive(cfg)`.
# `preds` maps target ids to successful nominal predictions or None.
def _helper_closure_model_column(
    cfg,
    derived,
    preds: Mapping[str, Any],
) -> dict[str, str]:
    diag = derived.diagnostics
    leaves = cfg.leaves

    def helper_leaf(path):
        x = leaves.get(path)
        return None if x is None else x.value

    def helper_diag_value(
        k,
        i=0,
    ) -> float | None:
        v = diag.get(k)
        return None if v is None else float(np.asarray(v, float).ravel()[i])

    # return the pinned choice of an uncertainty entry, or its nominal choice when unpinned.
    def helper_entry_nominal(name):
        e = cfg.uncertainty.get(name)
        return None if e is None else (e.pinned if e.pinned is not None else e.fields.get("nominal"))

    def helper_pred_text(tid) -> str:
        v = preds.get(tid)
        return _helper_fmt_value(v) if v is not None else "-"
    fwhm_pm, disturbance_pm_per_k = helper_diag_value("fwhm_pm"), helper_diag_value("disturbance_pm_per_k")
    return {
        "dlambda-dt": f"{_helper_fmt_num(helper_leaf('ring.thermal.dlambda_dt_pm_per_k'))} pm/K at "
                      f"{_helper_fmt_num(helper_leaf('ring.thermal.dlambda_dt_ref_ring_temp_c'))} degC (hypothesis "
                      f"{helper_entry_nominal('thermo_optic')}), {_helper_fmt_num(disturbance_pm_per_k)} pm/K at the lock "
                      f"temperature {_helper_fmt_num(helper_diag_value('t_ring_lock_c'))} degC; CAL-6 apparent sensitivity "
                      f"{helper_pred_text('CAL-6')} pm/K",
        "fsr": f"{_helper_fmt_num(helper_diag_value('fsr_thz'))} THz = {_helper_fmt_num(helper_diag_value('fsr_nm'))} nm (hypothesis "
               f"{helper_entry_nominal('fsr')})",
        "thickness": f"{_helper_fmt_num(helper_leaf('ring.geometry.film_nm'))} nm (hypothesis {helper_entry_nominal('film_thickness')})",
        "q": f"Q_L {_helper_fmt_num(helper_leaf('ring.optics.q_loaded'))}; CAL-1 replica {helper_pred_text('CAL-1')}",
        "heater-efficiency": f"{_helper_fmt_num(helper_diag_value('heater_efficiency_nm_per_mw'))} nm/mW (R2 from P_FSR "
                             f"{_helper_fmt_num(helper_leaf('ring.heater.p_fsr_mw'))} mW and the FSR)",
        "rth": f"{_helper_fmt_num(helper_diag_value('z_heater_ring_k_per_mw'))} K/mW (heater to ring, nominal world)",
        "reloma-level": f"CAL-14 replica {helper_pred_text('CAL-14')} dB",
        "reloma-curvature": (f"FWHM / (dlambda/dT at lock) = {_helper_fmt_num(fwhm_pm)} pm / "
                             f"{_helper_fmt_num(disturbance_pm_per_k)} pm/K = "
                             f"{_helper_fmt_num(fwhm_pm / disturbance_pm_per_k if fwhm_pm and disturbance_pm_per_k else None)}"
                             " K"),
        "aggressor-rate": f"CAL-13b replica {helper_pred_text('CAL-13b')} K/s (scenario calibration)",
        "g25-topology": f"add-drop, kappa_d/kappa {_helper_fmt_num(helper_leaf('ring.optics.kappa_d_over_kappa'))}; the replicas "
                        "also report the all-pass reading as a variant",
        "eo-bandwidth": f"CAL-10 replica {helper_pred_text('CAL-10')} GHz at 1 V, VAL-3a {helper_pred_text('VAL-3a')} GHz at 2 V",
        "rom-dc-scale": (f"{_helper_fmt_value(diag['rom_dc_scale'])}" if "rom_dc_scale" in diag else
                         "not computed: the preset uses the interim thermal model (no FEM ROM)"),
        "crosstalk-dynamics": _helper_crosstalk_model(cfg, derived, helper_entry_nominal("thermal.stack")),
    }


# build section 2 Markdown - one row per conflict with evidence, model choice and closure tests.
def _helper_section_closure(
    cfg,
    derived,
    data: Mapping,
) -> list[str]:
    preds = {r["id"]: (r.get("predicted") if r.get("replica_status") == "ok" else None)
             for r in (data.get("predictions") or {}).get("records", [])}
    model = _helper_closure_model_column(cfg, derived, preds)
    tests = _io_closure_tests()
    out = ["## 2. Closure and conflict table", "", '<a id="closure"></a>', "",
           "Published numbers that do not close through `derive()`. Each row is an open conflict; the model column "
           f"shows what preset `{cfg.name}` uses. CI keeps them visible through `xfail(strict=True, "
           "reason='VALIDATION.md#closure-<id>')` tests in `tests/closure/`; a row without a test is "
           "listed as such.", "", "| id | quantity | conflicting evidence | model (this preset) | closure test |",
           "|---|---|---|---|---|"]
    missing = []
    for slug, quantity, evidence in CLOSURE_ROWS:
        test_ids = tests.get(slug)
        if not test_ids:
            missing.append(slug)
        out.append(f'| <a id="closure-{slug}"></a>closure-{slug} | {_helper_md_cell(quantity)} | {_helper_md_cell(evidence)} | '
                   f"{_helper_md_cell(model.get(slug))} | {', '.join(test_ids) if test_ids else 'none yet'} |")
    out.append("")
    if missing:
        out += [f"{len(missing)} of {len(CLOSURE_ROWS)} rows have no xfail(strict=True) closure test yet "
                "(requested in archive/docs/handoff/integrator.md section 9.4).", ""]
    return out
