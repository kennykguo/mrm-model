# Write a validation report from simulated measurements and the targets for the selected device.
# `io_generate_report()` computes cached parts and writes the report.
# `helper_render_report()` builds Markdown and SVG charts from that cache plus the current preset and target files.
# `io_run_report_command()` runs the command line - `mrm report` or `python -m mrm.validation.report [--preset lightmatter_2026_eight_ring_transmitter]`.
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
# see docs/research/07_DESIGN_CRITIQUE.md, 'Reports, golden traces and reproducibility'.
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
    LIGHTMATTER_2025_DEFAULT,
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
    helper_companion_lightmatter_2025,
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
    'LIGHTMATTER_2025_DEFAULT',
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
    'helper_companion_lightmatter_2025',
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
# it defaults to docs/results/HARDWARE-COMPARISON.md.
# write SVG charts when `charts` is True.
# store them in `chart_dir`, or the report's .data folder.
def helper_render_report(
    data: Mapping,  # data = cache (mixed units) - saved report parts keyed by part name, with their records - type Mapping
    *,
    preset: str,  # preset = preset (1) - LIGHTMATTER_2026 preset the report is about - type str
    lightmatter_2025_preset: str | None = None,  # lightmatter_2025_preset = bench preset (1) - LIGHTMATTER_2025 preset for bench targets, or None for the companion of preset - type str or None
    stamp: Mapping | None = None,  # stamp = stamp (1) - date, commit and dirty fields, or None for today and the current git state - type Mapping or None
    doc_text: str | None = None,  # doc_text = document (1) - text holding the frozen-targets block, or None to read docs/results/HARDWARE-COMPARISON.md - type str or None
    charts: bool = True,  # charts = charts (1) - whether to write the SVG charts - type bool
    chart_dir: Path | None = None,  # chart_dir = folder (1) - destination of the charts, or None for the report's .data folder - type Path or None
    report_dir: Path | None = None,  # report_dir = folder (1) - directory that chart links are relative to, or None for the default report's directory - type Path or None
) -> str:  # return = report (1) - Markdown text of the whole report, ending in one newline - type str
    from mrm.params.derive import assembly_nominal_diagnostics
    lightmatter_2025 = helper_companion_lightmatter_2025(preset, lightmatter_2025_preset)
    presets = {"LIGHTMATTER_2026": preset, "LIGHTMATTER_2025": lightmatter_2025}
    default_report = helper_default_report_path(preset)
    chart_dir = chart_dir or helper_report_assets(default_report)
    report_dir = report_dir or default_report.parent
    # a caller-supplied document replaces docs/results/HARDWARE-COMPARISON.md as the source of the frozen block.
    doc_text = DOC_PATH.read_text(encoding="utf-8") if doc_text is None else doc_text
    block = _helper_frozen_block(doc_text)
    # without a stamp, the report is dated today at the current commit.
    if stamp is None:
        git = _io_git_stamp()
        stamp = {"date": datetime.date.today().isoformat(), "commit": git["commit"], "dirty": git["dirty"]}
    stamp_record = {"preset": preset, "lightmatter_2025_preset": lightmatter_2025, "date": stamp.get("date"), "commit": stamp.get("commit"),
                    "dirty": stamp.get("dirty")}        # the report-stamp record (read back by io_read_stamp)
    cfg = _io_load_cfg(preset)
    # the closure and generation sections use the nominal diagnostics of the preset, computed with warnings suppressed.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        derived = assembly_nominal_diagnostics(cfg)
    header_errs = targets_io.validation_header_errors(None)
    # the header copies the frozen block, records the stamp, and states whether the frozen hashes still match.
    out = ["# Validation report", "", block, "",
           f"<!-- report-stamp {json.dumps(stamp_record, sort_keys=True)} -->",
           f"Generated by `python -m mrm.validation.report --preset {preset}` (also `mrm report`) on "
           f"{stamp_record['date']} from commit `{stamp_record['commit']}`"
           f"{' with uncommitted changes' if stamp_record['dirty'] else ''}. Preset `{preset}` "
           f"(config hash `{cfg.helper_device_fingerprint()[:16]}`; files {', '.join(f'`{f}`' for f in cfg.files)}); LIGHTMATTER_2025 bench targets on "
           f"`{lightmatter_2025}`. Do not edit by hand: every section below is generated.", "",
           "The two held-out target files above were frozen before any calibration fit or controller comparison; "
           "the block is owned by the target split and copied verbatim. The hashes are of the file "
           "bytes with CRLF read as LF; any other edit is a re-freeze (`mrm/validation/targets/README.md`). "
           "Frozen-hash check now: " + ("**OK**" if not header_errs else "**FAILED**: " + "; ".join(header_errs))
           + ".", "",
           f"Saved calculations and their dates are in [report_data.json]({helper_chart_link(chart_dir / 'report_data.json', report_dir)}).", "",
           "| part | computed (UTC) | commit | wall (s) | peak RSS (GB) | presets (config hash) |",
           "|---|---|---|---|---|---|"]
    # one table row per cached part records when and from what inputs it was computed.
    out += [_helper_part_table_row(p, data.get(p)) for p in PARTS]
    stale = _validation_staleness(data, presets)
    out += [""]
    if stale:
        # stale cached parts are listed so the reader knows which to recompute.
        out += ["**Stale parts** (recompute them): " + "; ".join(stale) + ".", ""]
    # the section index and the seven generated sections follow the header.
    out += ["Sections: [1 targets](#targets) . [2 closure](#closure) . [3 identifiability](#identifiability) . "
            "[4 uncertainty](#uncertainty) . [5 ranking](#ranking) . [6 generation mix](#generation) . "
            "[7 textbook](#textbook) . [contamination warnings](#contamination)", ""]
    out += _helper_section_targets(data, presets, chart_dir, charts, report_dir)
    out += _helper_section_closure(cfg, derived, _io_load_cfg(lightmatter_2025), data)
    out += _helper_section_identifiability(cfg, data, preset, chart_dir, charts, report_dir)
    out += _helper_section_uncertainty(data, chart_dir, charts, report_dir)
    out += _helper_section_ranking(data)
    # the generation, textbook and contamination sections read no cached part.
    out += _helper_section_generation(cfg, derived)
    out += _helper_section_textbook(cfg)
    out += _helper_section_contamination()
    # join the lines and end the file with exactly one newline.
    return "\n".join(out).rstrip("\n") + "\n"


# driver and command line
# compute requested parts, save the cache and write the report.
# return the report path.
# `recompute` defaults to all `PARTS`.
# an empty sequence selects fast mode.
# save the cache to the report's .data folder after each part so later failures retain completed results.
# write the report to `out`, or runs/model-validation-results/<preset>/report.md by default.
# `n_base` sets Sobol base rows.
# `compare_worlds` sets Latin-hypercube worlds for the compare.
# `compare_run` reads an existing compare run instead of starting one.
def io_generate_report(
    preset: str = "lightmatter_2026_eight_ring_transmitter",  # preset = preset (1) - LIGHTMATTER_2026 preset the report is about - type str
    *,
    lightmatter_2025_preset: str | None = None,  # lightmatter_2025_preset = bench preset (1) - LIGHTMATTER_2025 preset for bench targets, or None for the companion of preset - type str or None
    recompute: Sequence[str] | None = None,  # recompute = parts (1) - names of the parts to compute, None for all PARTS or empty for fast mode - type Sequence[str] or None
    out: str | Path | None = None,  # out = report path (1) - report file to write, or None for runs/model-validation-results/<preset>/report.md - type str, Path or None
    n_base: int = 128,  # n_base = n (rows) - Sobol base rows of the sensitivity part - type int
    compare_worlds: int = 256,  # compare_worlds = worlds (1) - Latin-hypercube worlds of the ranking compare - type int
    compare_run: str | Path | None = None,  # compare_run = run directory (1) - existing compare run to read, or None to start one - type str, Path or None
    n_threads: int = 4,  # n_threads = threads (1) - kernel threads of the sensitivity and ranking parts - type int
    stamp: Mapping | None = None,  # stamp = stamp (1) - date, commit and dirty fields, or None for today and the current git state - type Mapping or None
    log: Callable[[str], None] = _io_log_to_stderr,  # log = logger (1) - receives one progress message per step - type Callable[[str], None]
) -> Path:  # return = report path (1) - file the report was written to - type Path
    # no recompute list selects every part.
    recompute = PARTS if recompute is None else tuple(recompute)
    # a part name outside PARTS has no computation.
    bad = set(recompute) - set(PARTS)
    # reject unknown parts before any expensive work starts.
    if bad:
        raise ValueError(f"unknown parts {sorted(bad)}; choose from {PARTS}")
    lightmatter_2025 = helper_companion_lightmatter_2025(preset, lightmatter_2025_preset)
    presets = {"LIGHTMATTER_2026": preset, "LIGHTMATTER_2025": lightmatter_2025}
    # load both presets first so a missing or invalid one fails before any expensive part.
    for name in presets.values():
        _io_load_cfg(name)                                    # a missing or invalid preset fails here, before any work
    # without an explicit output, the report goes to its default path under runs/.
    out = Path(out) if out is not None else helper_default_report_path(preset)
    # The target freeze is an input to every report, including the next run.
    if out.resolve() == DOC_PATH.resolve():
        raise ValueError(f"{out} holds the frozen target register. Choose a report output under runs/.")
    directory = helper_report_assets(out)
    data = io_load_report_data(preset, directory)
    data["schema"], data["preset"] = SCHEMA, preset
    # compute each requested part in turn and save the cache after each one.
    for p in recompute:
        # announce the part before its computation starts.
        log(f"report: computing {p} on {presets}")
        # the measurement sweep predicts every target on both presets.
        if p == "predictions":
            data[p] = assembly_report_predictions(presets, log=log)
        elif p == "identifiability":
            # the identifiability study uses both presets.
            data[p] = assembly_identifiability_study(presets, log=log)
        elif p == "sensitivity":
            # the Sobol study uses the LIGHTMATTER_2026 preset with n_base base rows.
            data[p] = assembly_sensitivity_study(preset, n_base=n_base, n_threads=n_threads, log=log)
        elif p == "ranking":
            # the controller ranking uses the LIGHTMATTER_2026 preset and the compare worlds or an existing compare run.
            data[p] = assembly_controller_ranking(preset, n_mc=compare_worlds, compare_run=compare_run, n_threads=n_threads,
                                      log=log)
        io_save_report_data(directory, data)                    # after every part, so a later failure keeps the earlier parts
    # A fast render can begin from an archived cache. Store the inputs beside the report its charts describe.
    if not recompute:
        io_save_report_data(directory, data)
    text = helper_render_report(data, preset=preset, lightmatter_2025_preset=lightmatter_2025_preset, stamp=stamp, chart_dir=directory, report_dir=out.parent)
    out.write_text(text, encoding="utf-8")
    # report the written path as the final progress message.
    log(f"report: wrote {out}")
    return out


# add report arguments to `p`, or create a new parser.
# `p` can be the `mrm report` subparser.
def assembly_report_parser(
    p: argparse.ArgumentParser | None = None,  # p = parser (1) - parser or mrm report subparser to extend, or None to create one - type argparse.ArgumentParser or None
) -> argparse.ArgumentParser:  # return = parser (1) - the parser holding the report options - type argparse.ArgumentParser
    p = p or argparse.ArgumentParser(prog="python -m mrm.validation.report", description='Write a validation report from simulated measurements and the targets for the selected device.')
    p.add_argument("--preset", default="lightmatter_2026_eight_ring_transmitter", help="preset the report is about (lightmatter_2026_eight_ring_transmitter, lightmatter_2026_eight_ring_transmitter_calibrated, ...)")
    p.add_argument("--lightmatter_2025-preset", default=None, help="LIGHTMATTER_2025 bench preset (default: the companion of --preset)")
    # a fast render and a partial recompute are alternative modes, so one group excludes the other.
    mode_group = p.add_mutually_exclusive_group()
    mode_group.add_argument("--fast", action="store_true", help="recompute nothing; re-render from the cached data")
    mode_group.add_argument("--recompute", default=None,
                            help=f"comma-separated parts to recompute (others from the cache): {','.join(PARTS)}")
    p.add_argument("--check", action="store_true",
                   help="fast render in memory and compare with the report file (keeps its stamp); exit 1 if stale")
    # the remaining options set the output file and the sizes of the expensive parts.
    p.add_argument("--out", default=None, help="report file (default runs/model-validation-results/<preset>/report.md)")
    p.add_argument("--sobol-n", type=int, default=128, help="Sobol base rows (worlds = n (top + 2))")
    p.add_argument("--compare-worlds", type=int, default=256, help="Latin-hypercube worlds of the section-5 compare")
    p.add_argument("--compare-run", default=None, help="reuse an existing compare run directory for section 5")
    p.add_argument("--threads", type=int, default=4, help="kernel threads")
    return p


# list reasons why the report file `out` is stale.
# return an empty list when it is current.
# check for text differences from a fast render with the saved stamp, missing charts and stale cached parts.
def validation_report_staleness(
    preset: str | None = None,  # preset = preset (1) - LIGHTMATTER_2026 preset to check, or None for the preset in the report stamp - type str or None
    out: str | Path | None = None,  # out = report path (1) - report file to check, or None for the default path of the preset - type str, Path or None
) -> list[str]:  # return = problems (1) - one message per reason the report is stale, empty when current - type list[str]
    # without an explicit path, check the default report of the preset, or of lightmatter_2026_eight_ring_transmitter.
    out = Path(out) if out is not None else helper_default_report_path(preset or "lightmatter_2026_eight_ring_transmitter")
    # a missing report cannot be compared with a render.
    if not out.is_file():
        return [f"Report file {out} is missing."]
    text = out.read_text(encoding="utf-8")
    stamp_record = io_read_stamp(text)
    # a report without a stamp has no recorded preset, date or commit to re-render with.
    if stamp_record is None:
        return [f"{out} has no report stamp: it was not generated by mrm.validation.report"]
    preset = preset or stamp_record["preset"]
    directory = helper_report_assets(out)
    # a fast render needs the cached report data.
    if not (directory / "report_data.json").is_file():
        return [f"Report data is missing from {directory}."]
    data = io_load_report_data(preset, directory)
    problems = []
    # re-render in memory with the saved stamp so only content changes differ.
    rendered_text = helper_render_report(data, preset=preset, lightmatter_2025_preset=stamp_record.get("lightmatter_2025_preset"), stamp=stamp_record,
                           charts=False, chart_dir=directory, report_dir=out.parent)
    # a differing render means the report text is out of date, and the first differing line locates it.
    if rendered_text != text:
        # the first differing line, or the end of the shorter text, locates the change.
        stored_lines, rendered_lines = text.splitlines(), rendered_text.splitlines()
        first_difference = next(
            (k for k in range(min(len(stored_lines), len(rendered_lines))) if stored_lines[k] != rendered_lines[k]),
            min(len(stored_lines), len(rendered_lines)))
        problems.append(
            f"{out} differs from a re-render at line {first_difference + 1}: run python -m mrm.validation.report --fast "
            f"--preset {preset}")
    # every chart image linked from the report must exist beside it.
    for m in re.finditer(r"!\[[^\]]*\]\(([^)]+)\)", text):
        # a link whose file is absent shows a broken chart.
        if not (out.parent / unquote(m.group(1))).is_file():
            problems.append(f"missing chart {m.group(1)}")
    # cached parts computed from older inputs are stale as well.
    problems += _validation_staleness(data, {"LIGHTMATTER_2026": preset, "LIGHTMATTER_2025": helper_companion_lightmatter_2025(preset, stamp_record.get("lightmatter_2025_preset"))})
    return problems


# run parsed report arguments for both `python -m` and `mrm report`.
def io_run_report_args(
    a: argparse.Namespace,  # a = arguments (1) - parsed report options from assembly_report_parser - type argparse.Namespace
) -> int:  # return = exit code (1) - 0 on success, 1 for a stale report or a failed run - type int
    # --check compares the saved report with a fast render and writes nothing.
    if a.check:
        # the default preset defers to the preset recorded in the report stamp.
        probs = validation_report_staleness(a.preset if a.preset != "lightmatter_2026_eight_ring_transmitter" else None, a.out)
        # print every staleness reason on standard error.
        for p in probs:
            print(p, file=sys.stderr)
        # a stale report exits 1 and a current one exits 0.
        return 1 if probs else 0
    # --fast recomputes nothing, no --recompute selects every part, and otherwise only the listed parts are computed.
    parts = () if a.fast else (None if a.recompute is None
                               else tuple(s for s in (x.strip() for x in a.recompute.split(",")) if s))
    # a failed run becomes a one-line message and exit code 1 for the command line.
    try:
        io_generate_report(a.preset, lightmatter_2025_preset=a.lightmatter_2025_preset, recompute=parts, out=a.out, n_base=a.sobol_n,
                 compare_worlds=a.compare_worlds, compare_run=a.compare_run, n_threads=a.threads)
    except Exception as e:                                              # noqa: BLE001
        # print the error class and message instead of a traceback.
        print(f"mrm report: {e.__class__.__name__}: {e}", file=sys.stderr)
        # exit code 1 tells the caller that the report run failed.
        return 1
    return 0


# parse `argv`, run the report command and return its exit code.
def io_run_report_command(
    argv: Sequence[str] | None = None,  # argv = arguments (1) - command-line words after the program name, or None for sys.argv - type Sequence[str] or None
) -> int:  # return = exit code (1) - exit status of the report command - type int
    # the report parser reads argv, and the parsed options select the check, fast render or recompute.
    return io_run_report_args(assembly_report_parser().parse_args(argv))


if __name__ == "__main__":
    sys.exit(io_run_report_command())
