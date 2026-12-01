# Run the offline heat-diffusion study. Normal G26 experiments use the measurement-anchored response.
# The extraction saves reduced heat responses for each heater family and film thickness.
# Start in heat_study/device.py for the assumed geometry and the material properties.
# mesh.py and diffusion.py turn a cross-section into a temperature field.
# observations.py samples temperatures where the optical mode and sensors sit.
# reduction.py fits the few time constants and gains stored in the response file.
# bank_check.py compares the assembled eight-ring response with the 3-D solution.
# imec.py repeats a published measurement for the VAL-8 comparison.
# The saved bank check missed its 10% error limit. See docs/KNOWN_ISSUES.md for the result.
#
# List stages and options with python -m mrm.params.extraction.thermal_fem --help.
# For solver dependencies and memory requirements see docs/handoff/extract_thermal.md.
from __future__ import annotations

import argparse
import dataclasses
import json
import pathlib
import sys
import tempfile

from mrm.params.extraction.heat_study.artifacts import (
    HEATER_EFFICIENCY_NM_PER_MW, _jsonable, artefact_paths, dlambda_dt_hypotheses, load_rom, rom_dc_scale,
    io_sha256_file, tool_versions, update_sidecar, write_artefact,
)
from mrm.params.extraction.heat_study.bank_check import (
    SUPERPOSITION_TARGET, bank_driven_rings, stage_three_d, superposition_record,
)
from mrm.params.extraction.heat_study.convergence import (
    CONV_CROSS, MESH_NOISE_REL, conservative_mesh_bound, convergence_study, key_metrics, richardson,
)
from mrm.params.extraction.heat_study.device import (
    AIR_K_W_PER_M_K, AIR_RHO_C_J_PER_M3_K, ASSUMPTIONS, CROSS_R_UM, FAMILIES, FILMS, OBSERVERS, OUT_DIR,
    PERMC, REPO, RING_SOURCES, SCHEMA, SCHEMA_VAL8, SITE_SOURCES, SOURCES, ThermalConfig, _LOG_T0, _film_k,
    default_config, log, material_table,
)
from mrm.params.extraction.heat_study.diffusion import AxisymFEM
from mrm.params.extraction.heat_study.extraction import TAUS_NOTE, extract, fit_ladder, stage_extract
from mrm.params.extraction.heat_study.imec import (
    IMEC_TARGETS, IMEC_UCUT, _dlambda_dt_arrays, _neff_femwell, imec_config, imec_material_table, imec_run,
    mode_dlambda_dt, stage_val8, write_val8_sidecar,
)
from mrm.params.extraction.heat_study.layered_check import (
    LayeredAnalytic, _graded_nodes, _layered_rects, layered_check_config, layered_tensor_mesh,
    stage_analytic,
)
from mrm.params.extraction.heat_study.mesh import (
    MeshSpec, Rect, _stack_rects, classify, mesh_axisym, mesh_spec_for, ring_geometry, site_geometry,
)
from mrm.params.extraction.heat_study.mesh3d import (
    Fem3D, Shape3, amg_factory, bank_geometry3d, locate_tets, mesh_3d, ring_points_3d, run_3d,
)
from mrm.params.extraction.heat_study.observations import (
    ModeWeight, ModelSet, _annulus_points, _bin_points, _disk_points, _heater_section_points,
    _mode_weight_arrays, _mode_weight_impl, _site_dist, build_ring_model, build_site_model,
    film_structures, mode_weight, observer_points, pair_list,
)
from mrm.params.extraction.heat_study.reduction import (
    CANCEL_CROSS, CANCEL_SELF, F_FIT_HZ, F_VER_HZ, FitResult, NONCOLLOCATED_BAND_FLOOR, T_FIT_S,
    _collocated, _fit_from_responses, _pair_model, _responses, build_roms, fit_models, reference_data,
    verify,
)
from mrm.params.extraction.heat_study.results import io_write_comparison
from mrm.params.extraction.heat_study.settings import RunOptions
from mrm.params.extraction.heat_study.sidecars import (
    analytic_disagreements, derive_sidecar_fields, g25_rom_dc_scales, stage_propagate,
)
from mrm.params.extraction.heat_study.uncertainty import (
    FAMILY_FIELDS, JAC_COMMON, JAC_FAMILY, NOT_SWEPT_RANGES, SWEEPS, T_SCALE_K, _metrics_for,
    assumption_ranges, stage_uncertainty, uncertainty,
)

__all__ = [
    'AIR_K_W_PER_M_K', 'AIR_RHO_C_J_PER_M3_K', 'ASSUMPTIONS', 'AxisymFEM', 'CANCEL_CROSS', 'CANCEL_SELF',
    'CONV_CROSS', 'CROSS_R_UM', 'FAMILIES', 'FAMILY_FIELDS', 'FILMS', 'F_FIT_HZ', 'F_VER_HZ', 'Fem3D',
    'FitResult', 'HEATER_EFFICIENCY_NM_PER_MW', 'IMEC_TARGETS', 'IMEC_UCUT', 'JAC_COMMON', 'JAC_FAMILY',
    'LayeredAnalytic', 'MESH_NOISE_REL', 'MeshSpec', 'ModeWeight', 'ModelSet', 'NONCOLLOCATED_BAND_FLOOR',
    'NOT_SWEPT_RANGES', 'OBSERVERS', 'OUT_DIR', 'PERMC', 'REPO', 'RING_SOURCES', 'Rect', 'RunOptions',
    'SCHEMA', 'SCHEMA_VAL8', 'SITE_SOURCES', 'SOURCES', 'STAGES', 'SUPERPOSITION_TARGET', 'SWEEPS',
    'Shape3', 'TAUS_NOTE', 'T_FIT_S', 'T_SCALE_K', 'ThermalConfig', '_LOG_T0', '_annulus_points',
    '_bin_points', '_collocated', '_disk_points', '_dlambda_dt_arrays', '_film_k', '_fit_from_responses',
    '_graded_nodes', '_heater_section_points', '_jsonable', '_layered_rects', '_metrics_for',
    '_mode_weight_arrays', '_mode_weight_impl', '_neff_femwell', '_pair_model', '_responses', '_site_dist',
    '_stack_rects', 'io_write_comparison', 'amg_factory', 'analytic_disagreements', 'artefact_paths',
    'assumption_ranges', 'bank_driven_rings', 'bank_geometry3d', 'build_ring_model', 'build_roms',
    'build_site_model', 'classify', 'conservative_mesh_bound', 'convergence_study', 'default_config',
    'derive_sidecar_fields', 'dlambda_dt_hypotheses', 'extract', 'film_structures', 'fit_ladder',
    'fit_models', 'g25_rom_dc_scales', 'imec_config', 'imec_material_table', 'imec_run', 'key_metrics',
    'layered_check_config', 'layered_tensor_mesh', 'load_rom', 'locate_tets', 'log', 'main',
    'material_table', 'mesh_3d', 'mesh_axisym', 'mesh_spec_for', 'mode_dlambda_dt', 'mode_weight',
    'observer_points', 'pair_list', 'reference_data', 'richardson', 'ring_geometry', 'ring_points_3d',
    'rom_dc_scale', 'run_3d', 'io_sha256_file', 'site_geometry', 'stage_analytic', 'stage_extract',
    'stage_propagate', 'stage_three_d', 'stage_uncertainty', 'stage_val8', 'superposition_record',
    'tool_versions', 'uncertainty', 'update_sidecar', 'verify', 'write_artefact', 'write_val8_sidecar',
]


# command line
# --stage choices.
# --stage all (the default) runs them in this order, explicit --stage flags in the order given
STAGES = ("extract", "uncertainty", "analytic", "3d", "val8", "propagate")


# Command line - run the chosen stages (default - all) for the chosen families and films.
def main(
    argv: list[str] | None = None,
) -> int:
    ap = argparse.ArgumentParser(prog="python -m mrm.params.extraction.thermal_fem", description='Heat-conduction FEM of a ring modulator in its chip stack, reduced to the thermal ROM that the simulator reads.')
    ap.add_argument("--family", choices=FAMILIES, action="append")
    ap.add_argument("--film", type=int, choices=FILMS, action="append")
    ap.add_argument("--stage", choices=STAGES + ("all",), action="append")
    ap.add_argument("--quick", action="store_true", help="cheap run used by the tests (writes to a temp dir)")
    ap.add_argument("--out", type=pathlib.Path, default=None, help="output directory (default mrm/data/extracted)")
    ap.add_argument("--h3d-levels", type=float, nargs="+", default=None,
                    help="3-D stage: single-ring mesh sizes at the ring, coarse to fine, um (default 0.5 0.35)")
    ap.add_argument("--h3d-bank", type=float, default=None, help="3-D stage: bank mesh size at the rings, um "
                                                                  "(default 0.4)")
    a = ap.parse_args(argv)
    fams = a.family or list(FAMILIES)
    films = a.film or list(FILMS)
    stages = a.stage or ["all"]
    if "all" in stages:
        stages = list(STAGES)
    opts = RunOptions.assembly_quick_options() if a.quick else RunOptions()
    if a.h3d_levels:
        opts = dataclasses.replace(opts, h3d_levels=tuple(sorted(a.h3d_levels, reverse=True)))
    if a.h3d_bank is not None:
        opts = dataclasses.replace(opts, h3d_bank=float(a.h3d_bank))
    out = a.out or (pathlib.Path(tempfile.gettempdir()) / "mrm_thermal_quick" if a.quick else OUT_DIR)
    out.mkdir(parents=True, exist_ok=True)
    log(f"stages {stages}, families {fams}, films {films}, out {out}")
    results = {}
    for st in stages:
        fn = globals()[f"stage_{st.replace('3d', 'three_d')}"]        # stage "3d" -> stage_three_d
        results[st] = fn(fams, films, opts, out)
    log("done")
    print(json.dumps(_jsonable({k: v for k, v in results.items() if k != "extract"}), indent=1)[:4000])
    return 0


if __name__ == "__main__":
    sys.exit(main())
