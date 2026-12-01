# Write a validation report from simulated measurements and the targets for the selected device.
# `io_generate_report()` computes cached parts and writes the report.
# `helper_render_report()` builds Markdown and SVG charts from that cache plus the current preset and target files.
# `io_run_report_command()` runs the command line - `mrm report` or `python -m mrm.validation.report [--preset g26]`.
# `PARTS` names the four expensive computations stored in `the report's .data folder`.
# `--fast` renders from that cache.
# `--recompute a,b` computes only the named parts.
# each part records its source hashes, presets, computation time and memory use.
# `validation_report_staleness()` compares a fast render with the saved report.
# `_section_*` functions build the seven report sections.
# they cover targets, closure conflicts, identifiability, uncertainty, controller rankings, generation mix and textbook disagreements.
# this file does not fit parameters.
# the Jacobian uses calibration targets at the preset values.
# the renderer copies the existing frozen-targets block byte for byte - `targets_io` owns that block.
# reporting/predictions.py runs the measurement sweep. Each other report section records when its results were computed.
# see docs/research/07_design_critique.md, 'Reports, golden traces and reproducibility'.
from __future__ import annotations

import argparse
import datetime
import json
import re
import sys
import warnings
from pathlib import Path
from typing import Callable, Mapping, Sequence
from urllib.parse import unquote

from mrm.validation import targets_io
from mrm.validation.reporting.calibration import (
    _validation_calibrated,
    _io_calibration_outputs,
    _validation_fit_target_audit,
    _helper_section_calibration_fit,
)
from mrm.validation.reporting.closure import (
    _io_closure_tests,
    _helper_section_closure,
)
from mrm.validation.reporting.definitions import (
    C_BLUE,
    C_GREY,
    C_INK,
    C_ORANGE,
    CAL_PARAMETERS,
    CALIBRATED_FLAGS,
    CLOSURE_ROWS,
    CODE_DEPS,
    COMPARE_FILE,
    DATA_ROOT,
    DOC_PATH,
    FIT_RECORD_PRESETS,
    G25_DEFAULT,
    PARTS,
    PRESETS_DIR,
    REPO,
    SCENARIO_REPLICAS,
    SCHEMA,
    SENS_CONTROLLER,
    SENS_METRICS,
    SENS_TOP,
    STAMP_RE,
    TARGET_FLAGS,
)
from mrm.validation.reporting.formatting import (
    _helper_fmt_num,
    _helper_md_cell,
)
from mrm.validation.reporting.interpretation import (
    _helper_section_contamination,
    _helper_section_generation,
    _helper_section_identifiability,
    _helper_section_ranking,
    _helper_section_textbook,
    _helper_section_uncertainty,
)
from mrm.validation.reporting.predictions import (
    _helper_jacobian_targets,
    _helper_residual_scales,
    assembly_identifiability_study,
    assembly_report_predictions,
)
from mrm.validation.reporting.provenance import (
    helper_chart_link,
    _helper_frozen_block,
    _io_git_stamp,
    _io_load_cfg,
    _io_log_to_stderr,
    _helper_part_table_row,
    _validation_staleness,
    _io_target_files_sha,
    helper_companion_g25,
    helper_report_assets,
    helper_default_report_path,
    io_validation_input_hashes,
    io_load_report_data,
    io_read_stamp,
    io_save_report_data,
)
from mrm.validation.reporting.ranking import (
    assembly_controller_ranking,
)
from mrm.validation.reporting.target_table import (
    _helper_section_targets,
)
from mrm.validation.reporting.uncertainty import (
    _assembly_sensitivity_experiment_yaml,
    assembly_sensitivity_study,
    assembly_world_summaries,
)

__all__ = [
    'CALIBRATED_FLAGS',
    'CAL_PARAMETERS',
    'CLOSURE_ROWS',
    'CODE_DEPS',
    'COMPARE_FILE',
    'C_BLUE',
    'C_GREY',
    'C_INK',
    'C_ORANGE',
    'DATA_ROOT',
    'DOC_PATH',
    'FIT_RECORD_PRESETS',
    'G25_DEFAULT',
    'PARTS',
    'PRESETS_DIR',
    'REPO',
    'SCENARIO_REPLICAS',
    'SCHEMA',
    'SENS_CONTROLLER',
    'SENS_METRICS',
    'SENS_TOP',
    'STAMP_RE',
    'TARGET_FLAGS',
    '_validation_calibrated',
    '_io_calibration_outputs',
    '_io_closure_tests',
    'helper_chart_link',
    '_validation_fit_target_audit',
    '_helper_fmt_num',
    '_helper_frozen_block',
    '_io_git_stamp',
    '_helper_jacobian_targets',
    '_io_load_cfg',
    '_io_log_to_stderr',
    '_helper_md_cell',
    '_helper_part_table_row',
    '_helper_residual_scales',
    '_helper_section_calibration_fit',
    '_helper_section_closure',
    '_helper_section_contamination',
    '_helper_section_generation',
    '_helper_section_identifiability',
    '_helper_section_ranking',
    '_helper_section_targets',
    '_helper_section_textbook',
    '_helper_section_uncertainty',
    '_assembly_sensitivity_experiment_yaml',
    '_validation_staleness',
    '_io_target_files_sha',
    'assembly_report_parser',
    'validation_report_staleness',
    'helper_companion_g25',
    'assembly_identifiability_study',
    'assembly_report_predictions',
    'assembly_controller_ranking',
    'assembly_sensitivity_study',
    'helper_report_assets',
    'helper_default_report_path',
    'assembly_world_summaries',
    'io_generate_report',
    'io_validation_input_hashes',
    'io_load_report_data',
    'io_run_report_command',
    'io_read_stamp',
    'helper_render_report',
    'io_run_report_args',
    'io_save_report_data',
]


# render - the whole report
# render the validation report from cached `data` and current preset and target files.
# `stamp` supplies date, commit and dirty fields.
# by default, use today and the current git state.
# `doc_text` supplies the frozen-targets block to copy verbatim.
# it defaults to docs/VALIDATION.md.
# write SVG charts when `charts` is True.
# store them in `chart_dir`, or the report's .data folder.
def helper_render_report(data: Mapping, *, preset: str, g25_preset: str | None = None, stamp: Mapping | None = None,
           doc_text: str | None = None, charts: bool = True, chart_dir: Path | None = None,
           report_dir: Path | None = None) -> str:
    from mrm.params.derive import assembly_nominal_diagnostics
    g25 = helper_companion_g25(preset, g25_preset)
    presets = {"G26": preset, "G25": g25}
    default_report = helper_default_report_path(preset)
    chart_dir = chart_dir or helper_report_assets(default_report)
    report_dir = report_dir or default_report.parent
    doc_text = DOC_PATH.read_text(encoding="utf-8") if doc_text is None else doc_text
    block = _helper_frozen_block(doc_text)
    if stamp is None:
        git = _io_git_stamp()
        stamp = {"date": datetime.date.today().isoformat(), "commit": git["commit"], "dirty": git["dirty"]}
    stamp_record = {"preset": preset, "g25_preset": g25, "date": stamp.get("date"), "commit": stamp.get("commit"),
                    "dirty": stamp.get("dirty")}        # the report-stamp record (read back by io_read_stamp)
    cfg = _io_load_cfg(preset)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        derived = assembly_nominal_diagnostics(cfg)
    header_errs = targets_io.validation_header_errors(None)
    out = ["# Validation report", "", block, "",
           f"<!-- report-stamp {json.dumps(stamp_record, sort_keys=True)} -->",
           f"Generated by `python -m mrm.validation.report --preset {preset}` (also `mrm report`) on "
           f"{stamp_record['date']} from commit `{stamp_record['commit']}`"
           f"{' with uncommitted changes' if stamp_record['dirty'] else ''}. Preset `{preset}` "
           f"(config hash `{cfg.helper_device_fingerprint()[:16]}`; files {', '.join(f'`{f}`' for f in cfg.files)}); G25 bench targets on "
           f"`{g25}`. Do not edit by hand: every section below is generated.", "",
           "The two held-out target files above were frozen before any calibration fit or controller comparison; "
           "the block is owned by the target split and copied verbatim. The hashes are of the file "
           "bytes with CRLF read as LF; any other edit is a re-freeze (`mrm/validation/targets/README.md`). "
           "Frozen-hash check now: " + ("**OK**" if not header_errs else "**FAILED**: " + "; ".join(header_errs))
           + ".", "",
           f"Saved calculations and their dates are in [report_data.json]({helper_chart_link(chart_dir / 'report_data.json', report_dir)}).", "",
           "| part | computed (UTC) | commit | wall (s) | peak RSS (GB) | presets (config hash) |",
           "|---|---|---|---|---|---|"]
    out += [_helper_part_table_row(p, data.get(p)) for p in PARTS]
    stale = _validation_staleness(data, presets)
    out += [""]
    if stale:
        out += ["**Stale parts** (recompute them): " + "; ".join(stale) + ".", ""]
    out += ["Sections: [1 targets](#targets) . [2 closure](#closure) . [3 identifiability](#identifiability) . "
            "[4 uncertainty](#uncertainty) . [5 ranking](#ranking) . [6 generation mix](#generation) . "
            "[7 textbook](#textbook) . [contamination warnings](#contamination)", ""]
    out += _helper_section_targets(data, presets, chart_dir, charts, report_dir)
    out += _helper_section_closure(cfg, derived, _io_load_cfg(g25), data)
    out += _helper_section_identifiability(cfg, data, preset, chart_dir, charts, report_dir)
    out += _helper_section_uncertainty(data, chart_dir, charts, report_dir)
    out += _helper_section_ranking(data)
    out += _helper_section_generation(cfg, derived)
    out += _helper_section_textbook(cfg)
    out += _helper_section_contamination()
    return "\n".join(out).rstrip("\n") + "\n"


# driver and command line
# compute requested parts, save the cache and write the report.
# return the report path.
# `recompute` defaults to all `PARTS`.
# an empty sequence selects fast mode.
# save the cache to the report's .data folder after each part so later failures retain completed results.
# write the report to `out`, or runs/validation/<preset>/report.md by default.
# `n_base` sets Sobol base rows.
# `compare_worlds` sets Latin-hypercube worlds for the compare.
# `compare_run` reads an existing compare run instead of starting one.
def io_generate_report(
    preset: str = "g26",
    *,
    g25_preset: str | None = None,
    recompute: Sequence[str] | None = None,
    out: str | Path | None = None,
    n_base: int = 128,
    compare_worlds: int = 256,
    compare_run: str | Path | None = None,
    n_threads: int = 4,
    stamp: Mapping | None = None,
    log: Callable[[str], None] = _io_log_to_stderr,
) -> Path:
    recompute = PARTS if recompute is None else tuple(recompute)
    bad = set(recompute) - set(PARTS)
    if bad:
        raise ValueError(f"unknown parts {sorted(bad)}; choose from {PARTS}")
    g25 = helper_companion_g25(preset, g25_preset)
    presets = {"G26": preset, "G25": g25}
    for name in presets.values():
        _io_load_cfg(name)                                    # a missing or invalid preset fails here, before any work
    out = Path(out) if out is not None else helper_default_report_path(preset)
    # The target freeze is an input to every report, including the next run.
    if out.resolve() == DOC_PATH.resolve():
        raise ValueError(f"{out} holds the frozen target register. Choose a report output under runs/.")
    directory = helper_report_assets(out)
    data = io_load_report_data(preset, directory)
    data["schema"], data["preset"] = SCHEMA, preset
    for p in recompute:
        log(f"report: computing {p} on {presets}")
        if p == "predictions":
            data[p] = assembly_report_predictions(presets, log=log)
        elif p == "identifiability":
            data[p] = assembly_identifiability_study(presets, log=log)
        elif p == "sensitivity":
            data[p] = assembly_sensitivity_study(preset, n_base=n_base, n_threads=n_threads, log=log)
        elif p == "ranking":
            data[p] = assembly_controller_ranking(preset, n_mc=compare_worlds, compare_run=compare_run, n_threads=n_threads,
                                      log=log)
        io_save_report_data(directory, data)                    # after every part, so a later failure keeps the earlier parts
    # A fast render can begin from an archived cache. Store the inputs beside the report its charts describe.
    if not recompute:
        io_save_report_data(directory, data)
    text = helper_render_report(data, preset=preset, g25_preset=g25_preset, stamp=stamp, chart_dir=directory, report_dir=out.parent)
    out.write_text(text, encoding="utf-8")
    log(f"report: wrote {out}")
    return out


# add report arguments to `p`, or create a new parser.
# `p` can be the `mrm report` subparser.
def assembly_report_parser(p: argparse.ArgumentParser | None = None) -> argparse.ArgumentParser:
    p = p or argparse.ArgumentParser(prog="python -m mrm.validation.report", description='Write a validation report from simulated measurements and the targets for the selected device.')
    p.add_argument("--preset", default="g26", help="preset the report is about (g26, g26_calibrated, ...)")
    p.add_argument("--g25-preset", default=None, help="G25 bench preset (default: the companion of --preset)")
    mode_group = p.add_mutually_exclusive_group()
    mode_group.add_argument("--fast", action="store_true", help="recompute nothing; re-render from the cached data")
    mode_group.add_argument("--recompute", default=None,
                            help=f"comma-separated parts to recompute (others from the cache): {','.join(PARTS)}")
    p.add_argument("--check", action="store_true",
                   help="fast render in memory and compare with the report file (keeps its stamp); exit 1 if stale")
    p.add_argument("--out", default=None, help="report file (default runs/validation/<preset>/report.md)")
    p.add_argument("--sobol-n", type=int, default=128, help="Sobol base rows (worlds = n (top + 2))")
    p.add_argument("--compare-worlds", type=int, default=256, help="Latin-hypercube worlds of the section-5 compare")
    p.add_argument("--compare-run", default=None, help="reuse an existing compare run directory for section 5")
    p.add_argument("--threads", type=int, default=4, help="kernel threads")
    return p


# list reasons why the report file `out` is stale.
# return an empty list when it is current.
# check for text differences from a fast render with the saved stamp, missing charts and stale cached parts.
def validation_report_staleness(preset: str | None = None, out: str | Path | None = None) -> list[str]:
    out = Path(out) if out is not None else helper_default_report_path(preset or "g26")
    if not out.is_file():
        return [f"Report file {out} is missing."]
    text = out.read_text(encoding="utf-8")
    stamp_record = io_read_stamp(text)
    if stamp_record is None:
        return [f"{out} has no report stamp: it was not generated by mrm.validation.report"]
    preset = preset or stamp_record["preset"]
    directory = helper_report_assets(out)
    if not (directory / "report_data.json").is_file():
        return [f"Report data is missing from {directory}."]
    data = io_load_report_data(preset, directory)
    problems = []
    rendered_text = helper_render_report(data, preset=preset, g25_preset=stamp_record.get("g25_preset"), stamp=stamp_record,
                           charts=False, chart_dir=directory, report_dir=out.parent)
    if rendered_text != text:
        stored_lines, rendered_lines = text.splitlines(), rendered_text.splitlines()
        first_difference = next(
            (k for k in range(min(len(stored_lines), len(rendered_lines))) if stored_lines[k] != rendered_lines[k]),
            min(len(stored_lines), len(rendered_lines)))
        problems.append(
            f"{out} differs from a re-render at line {first_difference + 1}: run python -m mrm.validation.report --fast "
            f"--preset {preset}")
    for m in re.finditer(r"!\[[^\]]*\]\(([^)]+)\)", text):
        if not (out.parent / unquote(m.group(1))).is_file():
            problems.append(f"missing chart {m.group(1)}")
    problems += _validation_staleness(data, {"G26": preset, "G25": helper_companion_g25(preset, stamp_record.get("g25_preset"))})
    return problems


# run parsed report arguments for both `python -m` and `mrm report`.
def io_run_report_args(a: argparse.Namespace) -> int:
    if a.check:
        probs = validation_report_staleness(a.preset if a.preset != "g26" else None, a.out)
        for p in probs:
            print(p, file=sys.stderr)
        return 1 if probs else 0
    parts = () if a.fast else (None if a.recompute is None
                               else tuple(s for s in (x.strip() for x in a.recompute.split(",")) if s))
    try:
        io_generate_report(a.preset, g25_preset=a.g25_preset, recompute=parts, out=a.out, n_base=a.sobol_n,
                 compare_worlds=a.compare_worlds, compare_run=a.compare_run, n_threads=a.threads)
    except Exception as e:                                              # noqa: BLE001
        print(f"mrm report: {e.__class__.__name__}: {e}", file=sys.stderr)
        return 1
    return 0


# parse `argv`, run the report command and return its exit code.
def io_run_report_command(argv: Sequence[str] | None = None) -> int:
    return io_run_report_args(assembly_report_parser().parse_args(argv))


if __name__ == "__main__":
    sys.exit(io_run_report_command())
