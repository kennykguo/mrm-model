# Run the offline heat-diffusion study. Normal LIGHTMATTER_2026 experiments use the measurement-anchored response.
# The extraction saves reduced heat responses for each heater family and film thickness.
# Start in heat_study/device.py for the assumed geometry and the material properties.
# mesh.py and diffusion.py turn a cross-section into a temperature field.
# observations.py samples temperatures where the optical mode and sensors sit.
# reduction.py fits the few time constants and gains stored in the response file.
# bank_check.py compares the assembled eight-ring response with the 3-D solution.
# imec.py repeats a published measurement for the VAL-8 comparison.
# The saved bank check missed its 10% error limit. See docs/results/KNOWN-LIMITATIONS.md for the result.
#
# List stages and options with python -m mrm.params.extraction.thermal_fem --help.
# For solver dependencies and memory requirements see docs/how-to/RERUN-A-SOLVER-STUDY.md.
from __future__ import annotations

import argparse
import dataclasses
import json
import pathlib
import sys
import tempfile

from mrm.params.extraction.heat_study.artifacts import (
    HEATER_EFFICIENCY_NM_PER_MW, _helper_jsonable, io_artefact_paths, physics_dlambda_dt_hypotheses, io_load_rom_artefact, physics_rom_dc_scale,
    io_sha256_file, helper_tool_versions, io_update_sidecar, io_write_artefact,
)
from mrm.params.extraction.heat_study.bank_check import (
    SUPERPOSITION_TARGET, helper_bank_driven_rings, io_stage_three_d, packing_superposition_record,
)
from mrm.params.extraction.heat_study.convergence import (
    CONV_CROSS, MESH_NOISE_REL, validation_conservative_mesh_bound, validation_mesh_convergence_study, physics_key_metrics, validation_richardson_mesh_error,
)
from mrm.params.extraction.heat_study.device import (
    AIR_K_W_PER_M_K, AIR_RHO_C_J_PER_M3_K, ASSUMPTIONS, CROSS_R_UM, FAMILIES, FILMS, OBSERVERS, OUT_DIR,
    PERMC, REPO, RING_SOURCES, SCHEMA, SCHEMA_VAL8, SITE_SOURCES, SOURCES, ThermalConfig, _LOG_T0, _physics_film_conductivity,
    assembly_default_config, io_log_progress, physics_material_table,
)
from mrm.params.extraction.heat_study.diffusion import AxisymFEM
from mrm.params.extraction.heat_study.extraction import TAUS_NOTE, io_extract_thermal_rom, solver_fit_ladder, io_stage_extract
from mrm.params.extraction.heat_study.imec import (
    IMEC_TARGETS, IMEC_UCUT, _physics_dlambda_dt_arrays, _physics_neff_femwell, assembly_imec_config, physics_imec_material_table, physics_imec_response,
    physics_mode_dlambda_dt, io_stage_val8, io_write_val8_sidecar,
)
from mrm.params.extraction.heat_study.layered_check import (
    LayeredAnalytic, _assembly_graded_nodes, _assembly_layered_rects, assembly_layered_check_config, assembly_layered_tensor_mesh,
    io_stage_analytic,
)
from mrm.params.extraction.heat_study.mesh import (
    MeshSpec, Rect, _assembly_stack_rects, helper_classify_points, assembly_axisym_mesh, assembly_mesh_spec, assembly_ring_geometry, assembly_site_geometry,
)
from mrm.params.extraction.heat_study.mesh3d import (
    Fem3D, Shape3, solver_amg_factory, assembly_bank_geometry_3d, helper_locate_tets, assembly_mesh_3d, helper_ring_observer_points_3d, physics_three_d_response,
)
from mrm.params.extraction.heat_study.observations import (
    ModeWeight, ModelSet, _helper_annulus_points, _helper_bin_points, _helper_disk_points, _helper_heater_section_points,
    _physics_mode_weight_arrays, _physics_mode_weight_points, _helper_site_distance, assembly_ring_model, assembly_site_model,
    assembly_film_structures, physics_mode_weight, helper_observer_points, helper_pair_list,
)
from mrm.params.extraction.heat_study.reduction import (
    CANCEL_CROSS, CANCEL_SELF, F_FIT_HZ, F_VER_HZ, FitResult, NONCOLLOCATED_BAND_FLOOR, T_FIT_S,
    _validation_collocated_pair, _solver_fit_from_responses, _assembly_pair_model, _packing_responses, assembly_roms, solver_fit_models, solver_reference_data,
    validation_rom_against_fem,
)
from mrm.params.extraction.heat_study.results import io_write_comparison
from mrm.params.extraction.heat_study.settings import RunOptions
from mrm.params.extraction.heat_study.sidecars import (
    validation_analytic_disagreements, packing_derived_sidecar_fields, physics_lightmatter_2025_rom_dc_scales, io_stage_propagate,
)
from mrm.params.extraction.heat_study.uncertainty import (
    FAMILY_FIELDS, JAC_COMMON, JAC_FAMILY, NOT_SWEPT_RANGES, SWEEPS, T_SCALE_K, _physics_metrics_for,
    packing_assumption_ranges, io_stage_uncertainty, physics_uncertainty_study,
)

__all__ = [
    'AIR_K_W_PER_M_K', 'AIR_RHO_C_J_PER_M3_K', 'ASSUMPTIONS', 'AxisymFEM', 'CANCEL_CROSS', 'CANCEL_SELF',
    'CONV_CROSS', 'CROSS_R_UM', 'FAMILIES', 'FAMILY_FIELDS', 'FILMS', 'F_FIT_HZ', 'F_VER_HZ', 'Fem3D',
    'FitResult', 'HEATER_EFFICIENCY_NM_PER_MW', 'IMEC_TARGETS', 'IMEC_UCUT', 'JAC_COMMON', 'JAC_FAMILY',
    'LayeredAnalytic', 'MESH_NOISE_REL', 'MeshSpec', 'ModeWeight', 'ModelSet', 'NONCOLLOCATED_BAND_FLOOR',
    'NOT_SWEPT_RANGES', 'OBSERVERS', 'OUT_DIR', 'PERMC', 'REPO', 'RING_SOURCES', 'Rect', 'RunOptions',
    'SCHEMA', 'SCHEMA_VAL8', 'SITE_SOURCES', 'SOURCES', 'STAGES', 'SUPERPOSITION_TARGET', 'SWEEPS',
    'Shape3', 'TAUS_NOTE', 'T_FIT_S', 'T_SCALE_K', 'ThermalConfig', '_LOG_T0', '_helper_annulus_points',
    '_helper_bin_points', '_validation_collocated_pair', '_helper_disk_points', '_physics_dlambda_dt_arrays', '_physics_film_conductivity', '_solver_fit_from_responses',
    '_assembly_graded_nodes', '_helper_heater_section_points', '_helper_jsonable', '_assembly_layered_rects', '_physics_metrics_for',
    '_physics_mode_weight_arrays', '_physics_mode_weight_points', '_physics_neff_femwell', '_assembly_pair_model', '_packing_responses', '_helper_site_distance',
    '_assembly_stack_rects', 'io_write_comparison', 'solver_amg_factory', 'validation_analytic_disagreements', 'io_artefact_paths',
    'packing_assumption_ranges', 'helper_bank_driven_rings', 'assembly_bank_geometry_3d', 'assembly_ring_model', 'assembly_roms',
    'assembly_site_model', 'helper_classify_points', 'validation_conservative_mesh_bound', 'validation_mesh_convergence_study', 'assembly_default_config',
    'packing_derived_sidecar_fields', 'physics_dlambda_dt_hypotheses', 'io_extract_thermal_rom', 'assembly_film_structures', 'solver_fit_ladder',
    'solver_fit_models', 'physics_lightmatter_2025_rom_dc_scales', 'assembly_imec_config', 'physics_imec_material_table', 'physics_imec_response', 'physics_key_metrics',
    'assembly_layered_check_config', 'assembly_layered_tensor_mesh', 'io_load_rom_artefact', 'helper_locate_tets', 'io_log_progress', 'io_thermal_fem_command',
    'physics_material_table', 'assembly_mesh_3d', 'assembly_axisym_mesh', 'assembly_mesh_spec', 'physics_mode_dlambda_dt', 'physics_mode_weight',
    'helper_observer_points', 'helper_pair_list', 'solver_reference_data', 'validation_richardson_mesh_error', 'assembly_ring_geometry', 'helper_ring_observer_points_3d',
    'physics_rom_dc_scale', 'physics_three_d_response', 'io_sha256_file', 'assembly_site_geometry', 'io_stage_analytic', 'io_stage_extract',
    'io_stage_propagate', 'io_stage_three_d', 'io_stage_uncertainty', 'io_stage_val8', 'packing_superposition_record',
    'helper_tool_versions', 'physics_uncertainty_study', 'io_update_sidecar', 'validation_rom_against_fem', 'io_write_artefact', 'io_write_val8_sidecar',
]


# command line
# --stage choices.
# --stage all (the default) runs them in this order, explicit --stage flags in the order given
STAGES = ("extract", "uncertainty", "analytic", "3d", "val8", "propagate")


# Command line - run the chosen stages (default - all) for the chosen families and films.
def io_thermal_fem_command(
    argv: list[str] | None = None,  # argv = argv (1) - command-line arguments after the program name, or None for argparse to read sys.argv - type list of str or None
) -> int:  # return = exit_status (1) - process exit code, 0 once every requested stage has run - type int scalar
    # declare the stage, family, film, output and 3-D mesh options of the thermal extraction.
    ap = argparse.ArgumentParser(prog="python -m mrm.params.extraction.thermal_fem", description='Heat-conduction FEM of a ring modulator in its chip stack, reduced to the thermal ROM that the simulator reads.')
    ap.add_argument("--family", choices=FAMILIES, action="append")
    ap.add_argument("--film", type=int, choices=FILMS, action="append")
    # --stage accepts each named stage or all, which expands to every stage in STAGES order.
    ap.add_argument("--stage", choices=STAGES + ("all",), action="append")
    ap.add_argument("--quick", action="store_true", help="cheap run used by the tests (writes to a temp dir)")
    ap.add_argument("--out", type=pathlib.Path, default=None, help="output directory (default mrm/data/extracted)")
    ap.add_argument("--h3d-levels", type=float, nargs="+", default=None,
                    help="3-D stage: single-ring mesh sizes at the ring, coarse to fine, um (default 0.5 0.35)")
    ap.add_argument("--h3d-bank", type=float, default=None, help="3-D stage: bank mesh size at the rings, um "
                                                                  "(default 0.4)")
    a = ap.parse_args(argv)
    # an omitted --family, --film or --stage flag selects every family, film and stage.
    fams = a.family or list(FAMILIES)
    films = a.film or list(FILMS)
    stages = a.stage or ["all"]
    # all runs every stage in STAGES order, so it replaces any explicit stage list.
    if "all" in stages:
        stages = list(STAGES)
    # --quick selects the cheap settings used by the tests, otherwise the full study options.
    opts = RunOptions.assembly_quick_options() if a.quick else RunOptions()
    # explicit 3-D single-ring mesh sizes replace the defaults, ordered coarse to fine.
    if a.h3d_levels:
        opts = dataclasses.replace(opts, h3d_levels=tuple(sorted(a.h3d_levels, reverse=True)))
    # an explicit 3-D bank mesh size at the rings (um) replaces the default.
    if a.h3d_bank is not None:
        opts = dataclasses.replace(opts, h3d_bank=float(a.h3d_bank))
    # --out wins. otherwise --quick writes to a temporary directory and a full run writes the committed artefacts.
    out = a.out or (pathlib.Path(tempfile.gettempdir()) / "mrm_thermal_quick" if a.quick else OUT_DIR)
    out.mkdir(parents=True, exist_ok=True)
    io_log_progress(f"stages {stages}, families {fams}, films {films}, out {out}")
    results = {}
    # run each requested stage in order and keep its result under the stage name.
    for st in stages:
        fn = globals()[f"io_stage_{st.replace('3d', 'three_d')}"]        # stage "3d" -> io_stage_three_d
        results[st] = fn(fams, films, opts, out)
    io_log_progress("done")
    print(json.dumps(_helper_jsonable({k: v for k, v in results.items() if k != "extract"}), indent=1)[:4000])
    return 0


if __name__ == "__main__":
    sys.exit(io_thermal_fem_command())
