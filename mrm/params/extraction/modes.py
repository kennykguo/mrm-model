# extract waveguide properties for the simulator, once, outside the control loop.
# `io_extract_cross_section` solves one cross-section and saves its effective index, group index, thermal shift, material overlaps, radiation loss, and geometry derivatives.
# `Extractor` caches the finite-element meshes used by these calculations.
# lengths in solver calls are in um.
# saved field names specify their units.
# the ring phase depends on the bent mode, not the straight-waveguide index.
# the primary FEM solver uses the exact anisotropic bend transform.
# the older isotropic approximation remains as a comparison.
# `io_bend_study` checks both against Bessel, Hankel, cylindrical Meep, and Tidy3D results.
# mesh refinements estimate discretization error.
# finite differences give thermal and geometry derivatives.
# overlap identities and independent solvers check them.
# the thermal shift includes both index change and Si thermal expansion.
# run with `python -m mrm.params.extraction.modes` through `tools/memguard.py --heavy`.
# `--quick` uses fewer solves and defaults to a temporary output directory.
# a full run defaults to the committed data directory and replaces its artifacts.
# `--assemble-study` combines stored results without running a solver.
# see docs/reference/ARCHITECTURE.md for artifact formats.
from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path

from mrm.params.extraction import common
from mrm.params.extraction.mode_study.bend_checks import (
    MEEP_CYL_FEM_PRED_RECORDED_UM,
    MEEP_CYL_LAM_GUESS_UM,
    MEEP_CYL_M,
    MEEP_CYL_R_UM,
    MEEP_SCRIPT,
    TIDY3D_T01_JSON,
    TIDY3D_V01_JSON,
    validation_bessel_benchmark,
    validation_meep_check,
    physics_meep_cylindrical_runs,
    validation_meep_order_sensitivity,
    validation_meep_series_verdict,
    validation_pml_benchmark_2d,
)
from mrm.params.extraction.mode_study.bend_study import assembly_stored_bend_study, io_bend_study
from mrm.params.extraction.mode_study.cross_section import io_extract_cross_section
from mrm.params.extraction.mode_study.extractor import Extractor, solver_slab_neff
from mrm.params.extraction.mode_study.mesh_checks import (
    solver_reference_radius,
    validation_mesh_convergence,
    validation_production_mesh_bias,
    validation_tidy3d_crosscheck_uncertainty,
)
from mrm.params.extraction.mode_study.properties import (
    validation_decea_comparison,
    validation_mode_families,
    physics_fractions_block,
    physics_index_weight_block,
    physics_jacobian_block,
    physics_wavelength_sweep,
    physics_radiation_loss,
    physics_slab_sweep,
    physics_thermal_sweep,
    validation_tidy3d_block,
)
from mrm.params.extraction.mode_study.settings import (
    CONV_QUANTITIES,
    LAM_GRID_NM,
    R_REF_RULE,
    R_REF_RULE_DECEA,
    SCHEMA,
    SCHEMA_STUDY,
    T_LIST_C,
    Settings,
)
from mrm.units import T0_K

__all__ = [
    'CONV_QUANTITIES', 'Extractor', 'LAM_GRID_NM', 'MEEP_CYL_FEM_PRED_RECORDED_UM',
    'MEEP_CYL_LAM_GUESS_UM', 'MEEP_CYL_M', 'MEEP_CYL_R_UM', 'MEEP_SCRIPT', 'R_REF_RULE',
    'R_REF_RULE_DECEA', 'SCHEMA', 'SCHEMA_STUDY', 'Settings', 'TIDY3D_T01_JSON', 'TIDY3D_V01_JSON',
    'T_LIST_C', 'assembly_stored_bend_study', 'io_bend_study', 'validation_bessel_benchmark', 'validation_decea_comparison',
    'io_extract_cross_section', 'validation_mode_families', 'solver_reference_radius', 'physics_fractions_block', 'physics_index_weight_block',
    'physics_jacobian_block', 'physics_wavelength_sweep', 'io_modes_command', 'validation_meep_check', 'physics_meep_cylindrical_runs',
    'validation_meep_order_sensitivity', 'validation_meep_series_verdict', 'validation_mesh_convergence', 'validation_pml_benchmark_2d',
    'validation_production_mesh_bias', 'physics_radiation_loss', 'solver_slab_neff', 'physics_slab_sweep', 'physics_thermal_sweep',
    'validation_tidy3d_block', 'validation_tidy3d_crosscheck_uncertainty',
]


# command line (see the module comments).
# returns the output directory (or the --meep-cyl-only file).
def io_modes_command(
    argv: list[str] | None = None,  # argv = argv (1) - command-line arguments after the program name, or None for argparse to read sys.argv - type list of str or None
) -> Path:  # return = out_path (1) - output directory, or the --meep-cyl-only JSON file - type Path
    # declare the cross-section, study, solver-switch and mesh-scale options of the mode extraction.
    parser = argparse.ArgumentParser(description='extract waveguide properties for the simulator, once, outside the control loop.')
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--xsec", nargs="*", default=["strip400x200", "rib160", "rib200", "decea2019"])
    parser.add_argument("--out", default=None)
    parser.add_argument("--study", choices=["yes", "no", "only"], default="yes")
    # these switches skip the Meep and Tidy3D comparisons.
    parser.add_argument("--no-meep", action="store_true")
    parser.add_argument("--no-tidy3d", action="store_true")
    parser.add_argument("--mesh-scale", type=float, default=None,
                        help="production FEM mesh scale (h_core = 10 nm x scale); default 1.5, first design 1.0")
    parser.add_argument("--conv-scales", type=float, nargs="+", default=None,
                        help="mesh-convergence scales; default 3.0 2.0 1.5 1.0, first design 2.0 1.4142 1.0 0.7071")
    parser.add_argument("--meep-pred-scale", type=float, default=None,
                        help="FEM mesh scale of the bend study's Meep-resonance predictions; default 1.0, first design "
                             "0.7071")
    # two light modes run only the cylindrical Meep rows or assemble the bend study from stored results.
    parser.add_argument("--meep-cyl-only", default=None, metavar="JSON",
                        help="run only the (light) cylindrical Meep runs of the bend study and write them to JSON")
    parser.add_argument("--assemble-study", nargs=2, default=None, metavar=("QUICK_STUDY_JSON", "MEEP_CYL_JSON"),
                        help="write modes_study_bend.json from stored results (a --quick study and the "
                             "--meep-cyl-only rows) and the committed modes artefacts, without any solver run")
    args = parser.parse_args(argv)
    # --assemble-study combines stored results and the committed modes artefacts without any solver run.
    if args.assemble_study:
        # an explicit --out wins, otherwise the study is written beside the committed artefacts.
        out_dir = Path(args.out) if args.out else common.DATA_DIR
        assembly_stored_bend_study(*args.assemble_study, out_dir=out_dir)
        common.io_log_progress(f"assembled modes_study_bend -> {out_dir}")
        # the assembled study is the only output of this mode.
        return out_dir
    # --meep-cyl-only runs only the light cylindrical Meep rows of the bend study and writes them to JSON.
    if args.meep_cyl_only:
        xs = common.XSECS["strip400x200"]
        # material indices at 1.31 um and the reference temperature, converted from C to K.
        n = common.physics_material_indices(xs, 1.31, common.T_REF_C + T0_K)
        rows = physics_meep_cylindrical_runs(R=MEEP_CYL_R_UM, m_order=MEEP_CYL_M, nsi=n["si"], nox=n["clad"],
                             lam_guess_um=MEEP_CYL_LAM_GUESS_UM)
        Path(args.meep_cyl_only).write_text(json.dumps(common._helper_jsonable(rows), indent=1))
        # the JSON rows are the only output of this mode.
        return Path(args.meep_cyl_only)
    # --quick selects the coarse test settings, otherwise the production settings.
    st = Settings.assembly_quick_settings() if args.quick else Settings()
    # --no-tidy3d skips the Tidy3D cross-check.
    if args.no_tidy3d:
        st.tidy3d = False
    # an explicit production mesh scale replaces the default.
    if args.mesh_scale is not None:
        st.mesh_scale = args.mesh_scale
    # an explicit mesh-convergence series replaces the default scales.
    if args.conv_scales is not None:
        st.conv_scales = tuple(args.conv_scales)
    if not any(abs(s - st.mesh_scale) < 1e-9 for s in st.conv_scales):
        # checked here, not after the convergence solves - validation_production_mesh_bias needs the production level
        parser.error(f"the convergence scales {list(st.conv_scales)} must include the production mesh scale "
                     f"{st.mesh_scale} (pass --conv-scales with it)")
    # an explicit mesh scale for the bend study's Meep-resonance predictions replaces the default.
    if args.meep_pred_scale is not None:
        st.meep_pred_scale = args.meep_pred_scale
    # an explicit --out directory receives the artefacts.
    if args.out:
        out_dir = Path(args.out)
    elif args.quick:  # a quick run without --out writes to a new temporary directory.
        out_dir = Path(tempfile.mkdtemp(prefix="mrm_modes_quick_"))
    else:  # a full run without --out replaces the committed artefacts.
        out_dir = common.DATA_DIR
    common.io_log_progress(f"output -> {out_dir}")
    # yes and only run the bend study against Bessel, Hankel, cylindrical Meep and Tidy3D results.
    if args.study in ("yes", "only"):
        io_bend_study(st, out_dir, meep=not args.no_meep)
    # every study choice except only also extracts the requested cross-sections.
    if args.study != "only":
        for name in args.xsec:  # solve and save each requested cross-section.
            io_extract_cross_section(common.XSECS[name], st, out_dir)
    common.io_log_progress("done")
    return out_dir


if __name__ == "__main__":
    io_modes_command()
