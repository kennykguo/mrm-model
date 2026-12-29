# Connect model consistency checks with their test locations and predictions.
from __future__ import annotations

import ast
import re
from typing import Any, Mapping

import numpy as np

from mrm.params import Config, Derived
from mrm.validation.reporting.definitions import (
    CLOSURE_ROWS,
    REPO,
)
from mrm.validation.reporting.formatting import (
    _helper_fmt_num,
    _helper_fmt_value,
    _helper_md_cell,
)


# read (reason, strict) from an xfail decorator call.
# return None for other expressions.
def _helper_xfail_reason(
    dec: ast.expr,  # dec = decorator (1) - decorator expression of a test function - type ast.expr
) -> tuple[
    str,  # return[0] = reason (1) - xfail reason text - type str
    bool,  # return[1] = strict (1) - whether the decorator sets strict=True - type bool
] | None:  # return = None - the decorator is not xfail with a string reason - type None
    # only a decorator call can carry xfail arguments.
    if not isinstance(dec, ast.Call):
        return None
    fn = dec.func
    # read the called name from an attribute or a plain name.
    name = fn.attr if isinstance(fn, ast.Attribute) else (fn.id if isinstance(fn, ast.Name) else None)
    # any other decorator call is not an xfail marker.
    if name != "xfail":
        return None
    kw = {k.arg: k.value for k in dec.keywords if k.arg}
    reason_node = kw.get("reason")
    # keep the reason only when it is a string constant.
    reason = (reason_node.value if isinstance(reason_node, ast.Constant) and isinstance(reason_node.value, str)
              else None)
    strict = kw.get("strict")
    # an xfail without a reason string gives None.
    return (reason, isinstance(strict, ast.Constant) and strict.value is True) if reason else None


# section 2 - closure and conflict table
# find closure-anchor links in xfail reasons.
# return test ids grouped by anchor.
def _io_closure_tests() -> dict[str, list[str]]:  # return = tests (1) - formatted test ids for each closure anchor slug - type dict[str, list[str]]
    found: dict[str, list[str]] = {}
    anchor_pattern = re.compile(r"VALIDATION\.md#closure-([a-z0-9-]+)")

    # inspect decorators so an anchor string inside a test body does not count as a closure test.
    # only xfail(reason=...) on a test function establishes the link.
    for test_path in sorted((REPO / "tests").rglob("test_*.py")):
        text = test_path.read_text(errors="replace")
        # skip a file without both an xfail marker and a closure anchor.
        if "xfail" not in text or "closure-" not in text:
            continue
        # parse the test file.
        try:
            tree = ast.parse(text)
        except SyntaxError:
            # skip a file that does not parse.
            continue
        # visit each function definition in the file.
        for node in ast.walk(tree):
            # only a function whose name starts with test can establish the link.
            if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) or not node.name.startswith("test"):
                continue
            # read each decorator of the test.
            for dec in node.decorator_list:
                xfail = _helper_xfail_reason(dec)
                # skip a decorator that is not xfail with a reason.
                if not xfail:
                    continue
                reason, strict = xfail
                # record each closure anchor named in the reason.
                for m in anchor_pattern.finditer(reason):
                    # mark a non-strict xfail beside the test id.
                    found.setdefault(m.group(1), []).append(
                        f"`{test_path.relative_to(REPO).as_posix()}::{node.name}`" + ("" if strict else " (not strict)"))
    return found


# describe nominal thermal coupling for the closure-crosstalk-dynamics row.
# for the interim model, report heater 1 to ring 0 DC gain as a share of heater 0 to ring 0 gain.
# report the residue-weighted mean time constant in ms and the far-site floor.
# `stack_hypothesis` is the nominal choice for the thermal.stack uncertainty entry.
def _helper_crosstalk_model(
    cfg: Config,  # cfg = preset (declared units) - loaded device configuration with its leaves - type Config
    derived: Derived,  # derived = nominal (mixed units) - derive(cfg) result with the thermal system and layout - type Derived
    stack_hypothesis: Any,  # stack_hypothesis = choice (1) - pinned or nominal choice of the thermal.stack entry - type Any
) -> str:  # return = text (mixed units) - model cell for the closure-crosstalk-dynamics row - type str
    system = getattr(getattr(derived.params, "thermal", None), "system", None)
    # without a thermal system or with fewer than two rings there is no ring-to-ring path.
    if system is None or system.n_rings < 2:
        return "no ring-to-ring path in this preset"
    # The nominal diagnostic realizes one device. Compare the two heaters at the same observer in that world.
    ring0_obs, heater0_src, heater1_src = system.ring_obs[0], system.heater_src[0], system.heater_src[1]
    self_lags = (system.lag_obs == ring0_obs) & (system.lag_src == heater0_src)
    cross_lags = (system.lag_obs == ring0_obs) & (system.lag_src == heater1_src)
    # Each residue contributes its full K/W after settling. Summing gives the temperature rise per watt.
    self_gain = float(system.res_k_per_w[0, self_lags].sum())
    cross_residues = system.res_k_per_w[0, cross_lags]
    cross_gain = float(cross_residues.sum())
    # A zero local gain cannot normalize the neighbouring heater's contribution.
    if self_gain == 0:
        return "The ring 0 heater has zero steady-state gain. A percentage relative to that heater is undefined."
    # The missing rise after a unit power step is the sum of residue * exp(-t/tau) over the path's lags.
    # Its time integral divided by the final gain gives a mean response time even for a path with several poles.
    if cross_gain == 0:
        return "Heater 1 has zero steady-state coupling to ring 0. Its response time cannot be normalized."
    # Weight each lag time by the fraction of the eventual rise it supplies.
    mean_time_s = float(cross_residues @ system.taus_s[0, cross_lags]) / cross_gain
    # convert the ring 0 to ring 1 distance from m to um.
    pitch_um = float(derived.params.layout.ring_distance_m[0, 1]) * 1e6
    # Only the measurement-anchored model defines a separate remote-site coupling floor.
    floor = cfg.leaves.get("ring.thermal.site_floor_frac") if system.meta.get("model") == "interim" else None
    # Presets without that parameter omit the site-floor sentence.
    floor_txt = (f" The remote-site gain floor is {_helper_fmt_num(100 * floor.value)}% of the local heater gain."
                 if floor is not None else "")
    # Report the ring-centre distance and the response of the actual realized path for this preset.
    return (f"Heater 1 to ring 0, {_helper_fmt_num(pitch_um)} µm centre to centre. "
            f"The steady rise is {_helper_fmt_num(100 * cross_gain / self_gain)}% of that from heater 0 at equal power. "
            f"The gain-weighted mean response time is {_helper_fmt_num(1000 * mean_time_s)} ms. "
            f"Package assumption: {stack_hypothesis}.{floor_txt}")



# Read the first nominal ring or bank value for a single-number report cell.
def _helper_first_diagnostic(
    diagnostics: Mapping,  # diagnostics = values (mixed units) - named outputs of the nominal device calculation - type Mapping
    key: str,  # key = name (1) - diagnostic named in the report row - type str
) -> float | None:  # return = value (diagnostic units) - first scalar entry or None when the diagnostic is unavailable - type float | None
    value = diagnostics.get(key)
    # A missing diagnostic leaves a blank cell. Taking element zero preserves the first ring without averaging the bank.
    return None if value is None else float(np.asarray(value, float).ravel()[0])


# build the preset's model cell for each conflict in `CLOSURE_ROWS`.
# `derived` is `derive(cfg)`.
# `preds` maps target ids to successful nominal predictions or None.
def _helper_closure_model_column(
    cfg: Config,  # cfg = preset (declared units) - loaded device configuration with its leaves and uncertainty entries - type Config
    derived: Derived,  # derived = nominal (mixed units) - derive(cfg) result with its diagnostics - type Derived
    bench: Config,  # bench = device (declared units) - LIGHTMATTER_2025 configuration used to reproduce its bench measurements - type Config
    preds: Mapping[str, Any],  # preds = predictions (target units) - successful nominal prediction or None for each target id - type Mapping[str, Any]
) -> dict[str, str]:  # return = cells (mixed units) - model column text for each closure row slug - type dict[str, str]
    diag = derived.diagnostics
    leaves = cfg.leaves

    # Only physical leaves have evidence records. A schema default alone cannot populate this column.
    leaf_values = {key: leaf.value for key, leaf in leaves.items()}
    # A pin fixes the hypothesis for this preset even if another choice is nominal in the parent device.
    choices = {key: entry.pinned if entry.pinned is not None else entry.fields.get("nominal")
               for key, entry in cfg.uncertainty.items()}
    # read the FWHM and the pm/K value at the lock temperature that two rows share.
    fwhm_pm, disturbance_pm_per_k = _helper_first_diagnostic(diag, "fwhm_pm"), _helper_first_diagnostic(diag, "disturbance_pm_per_k")
    # fill each row; the FWHM ratio needs both values, and rom_dc_scale appears only when the preset computes it.
    return {
        "dlambda-dt": f"{_helper_fmt_num(leaf_values.get('ring.thermal.dlambda_dt_pm_per_k'))} pm/K at "
                      f"{_helper_fmt_num(leaf_values.get('ring.thermal.dlambda_dt_ref_ring_temp_c'))} degC (hypothesis "
                      f"{choices.get('thermo_optic')}), {_helper_fmt_num(disturbance_pm_per_k)} pm/K at the lock "
                      f"temperature {_helper_fmt_num(_helper_first_diagnostic(diag, 't_ring_lock_c'))} degC; CAL-6 apparent sensitivity "
                      f"{_helper_fmt_value(preds.get('CAL-6'))} pm/K",
        "fsr": f"{_helper_fmt_num(_helper_first_diagnostic(diag, 'fsr_thz'))} THz = {_helper_fmt_num(_helper_first_diagnostic(diag, 'fsr_nm'))} nm (hypothesis "
               f"{choices.get('fsr')})",
        "thickness": f"{_helper_fmt_num(leaf_values.get('ring.geometry.film_nm'))} nm (hypothesis {choices.get('film_thickness')})",
        "q": f"Q_L {_helper_fmt_num(leaf_values.get('ring.optics.q_loaded'))}; CAL-1 replica {_helper_fmt_value(preds.get('CAL-1'))}",
        "heater-efficiency": f"{_helper_fmt_num(_helper_first_diagnostic(diag, 'heater_efficiency_nm_per_mw'))} nm/mW (R2 from P_FSR "
                             f"{_helper_fmt_num(leaf_values.get('ring.heater.p_fsr_mw'))} mW and the FSR)",
        "rth": f"{_helper_fmt_num(_helper_first_diagnostic(diag, 'z_heater_ring_k_per_mw'))} K/mW (heater to ring, nominal world)",
        "reloma-level": f"CAL-14 replica {_helper_fmt_value(preds.get('CAL-14'))} dB",
        "reloma-curvature": (f"FWHM / (dlambda/dT at lock) = {_helper_fmt_num(fwhm_pm)} pm / "
                             f"{_helper_fmt_num(disturbance_pm_per_k)} pm/K = "
                             f"{_helper_fmt_num(fwhm_pm / disturbance_pm_per_k if fwhm_pm and disturbance_pm_per_k else None)}"
                             " K"),
        "aggressor-rate": f"CAL-13b replica {_helper_fmt_value(preds.get('CAL-13b'))} K/s (scenario calibration)",
        "lightmatter_2025-topology": f"LIGHTMATTER_2025 bench `{bench.name}` uses a drop-port fraction of "
                        f"{_helper_fmt_num(bench.helper_device_value('ring.optics.kappa_d_over_kappa'))}. "
                        "The spectral measurement also compares all-pass and add-drop interpretations.",
        "eo-bandwidth": f"CAL-10 replica {_helper_fmt_value(preds.get('CAL-10'))} GHz at 1 V, VAL-3a {_helper_fmt_value(preds.get('VAL-3a'))} GHz at 2 V",
        "rom-dc-scale": (f"{_helper_fmt_value(diag['rom_dc_scale'])}" if "rom_dc_scale" in diag else
                         "not computed: the preset uses the interim thermal model (no FEM ROM)"),
        "crosstalk-dynamics": _helper_crosstalk_model(cfg, derived, choices.get("thermal.stack")),
    }


# build section 2 Markdown - one row per conflict with evidence, model choice and closure tests.
def _helper_section_closure(
    cfg: Config,  # cfg = preset (declared units) - loaded device configuration named in the table text - type Config
    derived: Derived,  # derived = nominal (mixed units) - derive(cfg) result for the model column - type Derived
    bench: Config,  # bench = device (declared units) - resolved LIGHTMATTER_2025 device used for the bench rows - type Config
    data: Mapping,  # data = sections (mixed units) - cached report data with the predictions part - type Mapping
) -> list[str]:  # return = lines (1) - Markdown lines for section 2 - type list[str]
    # keep each successful prediction, and None for any other status.
    preds = {r["id"]: (r.get("predicted") if r.get("replica_status") == "ok" else None)
             for r in (data.get("predictions") or {}).get("records", [])}
    model = _helper_closure_model_column(cfg, derived, bench, preds)
    tests = _io_closure_tests()
    out = ["## 2. Closure and conflict table", "", '<a id="closure"></a>', "",
           "Published numbers that do not close through `derive()`. Each row is an open conflict; the model column "
           f"shows what preset `{cfg.name}` uses. CI keeps them visible through `xfail(strict=True, "
           "reason='VALIDATION.md#closure-<id>')` tests in `tests/closure/`; a row without a test is "
           "listed as such.", "", "| id | quantity | conflicting evidence | model (this preset) | closure test |",
           "|---|---|---|---|---|"]
    missing = []
    # add one row per conflict.
    for slug, quantity, evidence in CLOSURE_ROWS:
        test_ids = tests.get(slug)
        # remember a row that has no closure test.
        if not test_ids:
            missing.append(slug)
        # list the closure tests, or 'none yet' when there are none.
        out.append(f'| <a id="closure-{slug}"></a>closure-{slug} | {_helper_md_cell(quantity)} | {_helper_md_cell(evidence)} | '
                   f"{_helper_md_cell(model.get(slug))} | {', '.join(test_ids) if test_ids else 'none yet'} |")
    out.append("")
    # state how many rows still lack a closure test.
    if missing:
        out += [f"{len(missing)} of {len(CLOSURE_ROWS)} rows have no xfail(strict=True) closure test yet "
                "(requested in archive/docs/handoff/integrator.md section 9.4).", ""]
    return out
