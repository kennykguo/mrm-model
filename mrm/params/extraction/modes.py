# extract waveguide properties for the simulator, once, outside the control loop.
# `extract_xsec` solves one cross-section and saves its effective index, group index, thermal shift, material overlaps, radiation loss, and geometry derivatives.
# `Extractor` caches the finite-element meshes used by these calculations.
# lengths in solver calls are in um.
# saved field names specify their units.
# the ring phase depends on the bent mode, not the straight-waveguide index.
# the primary FEM solver uses the exact anisotropic bend transform.
# the older isotropic approximation remains as a comparison.
# `bend_study` checks both against Bessel, Hankel, cylindrical Meep, and Tidy3D results.
# mesh refinements estimate discretization error.
# finite differences give thermal and geometry derivatives.
# overlap identities and independent solvers check them.
# the thermal shift includes both index change and Si thermal expansion.
# run with `python -m mrm.params.extraction.modes` through `tools/memguard.py --heavy`.
# `--quick` uses fewer solves and defaults to a temporary output directory.
# a full run defaults to the committed data directory and replaces its artifacts.
# `--assemble-study` combines stored results without running a solver.
# see docs/ARCHITECTURE.md for artifact formats.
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
    bessel_benchmark,
    meep_check,
    meep_cyl_runs,
    meep_order_sensitivity,
    meep_series_verdict,
    pml_benchmark_2d,
)
from mrm.params.extraction.mode_study.bend_study import assemble_bend_study, bend_study
from mrm.params.extraction.mode_study.cross_section import extract_xsec
from mrm.params.extraction.mode_study.extractor import Extractor, slab_neff
from mrm.params.extraction.mode_study.mesh_checks import (
    find_r_ref,
    mesh_convergence,
    production_mesh_bias,
    tidy3d_crosscheck_uncertainty,
)
from mrm.params.extraction.mode_study.properties import (
    decea_compare,
    family_block,
    fractions_block,
    index_weight_block,
    jacobian_block,
    lambda_sweep,
    radiation_loss,
    slab_sweep,
    thermal_sweep,
    tidy3d_block,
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
    'T_LIST_C', 'assemble_bend_study', 'bend_study', 'bessel_benchmark', 'decea_compare',
    'extract_xsec', 'family_block', 'find_r_ref', 'fractions_block', 'index_weight_block',
    'jacobian_block', 'lambda_sweep', 'main', 'meep_check', 'meep_cyl_runs',
    'meep_order_sensitivity', 'meep_series_verdict', 'mesh_convergence', 'pml_benchmark_2d',
    'production_mesh_bias', 'radiation_loss', 'slab_neff', 'slab_sweep', 'thermal_sweep',
    'tidy3d_block', 'tidy3d_crosscheck_uncertainty',
]


# command line (see the module comments).
# returns the output directory (or the --meep-cyl-only file).
def main(
    argv: list[str] | None = None,
):
    parser = argparse.ArgumentParser(description='extract waveguide properties for the simulator, once, outside the control loop.')
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--xsec", nargs="*", default=["strip400x200", "rib160", "rib200", "decea2019"])
    parser.add_argument("--out", default=None)
    parser.add_argument("--study", choices=["yes", "no", "only"], default="yes")
    parser.add_argument("--no-meep", action="store_true")
    parser.add_argument("--no-tidy3d", action="store_true")
    parser.add_argument("--mesh-scale", type=float, default=None,
                        help="production FEM mesh scale (h_core = 10 nm x scale); default 1.5, first design 1.0")
    parser.add_argument("--conv-scales", type=float, nargs="+", default=None,
                        help="mesh-convergence scales; default 3.0 2.0 1.5 1.0, first design 2.0 1.4142 1.0 0.7071")
    parser.add_argument("--meep-pred-scale", type=float, default=None,
                        help="FEM mesh scale of the bend study's Meep-resonance predictions; default 1.0, first design "
                             "0.7071")
    parser.add_argument("--meep-cyl-only", default=None, metavar="JSON",
                        help="run only the (light) cylindrical Meep runs of the bend study and write them to JSON")
    parser.add_argument("--assemble-study", nargs=2, default=None, metavar=("QUICK_STUDY_JSON", "MEEP_CYL_JSON"),
                        help="write modes_study_bend.json from stored results (a --quick study and the "
                             "--meep-cyl-only rows) and the committed modes artefacts, without any solver run")
    args = parser.parse_args(argv)
    if args.assemble_study:
        out_dir = Path(args.out) if args.out else common.DATA_DIR
        assemble_bend_study(*args.assemble_study, out_dir=out_dir)
        common.log(f"assembled modes_study_bend -> {out_dir}")
        return out_dir
    if args.meep_cyl_only:
        xs = common.XSECS["strip400x200"]
        n = common.indices(xs, 1.31, common.T_REF_C + T0_K)
        rows = meep_cyl_runs(R=MEEP_CYL_R_UM, m_order=MEEP_CYL_M, nsi=n["si"], nox=n["clad"],
                             lam_guess_um=MEEP_CYL_LAM_GUESS_UM)
        Path(args.meep_cyl_only).write_text(json.dumps(common._jsonable(rows), indent=1))
        return Path(args.meep_cyl_only)
    st = Settings.assembly_quick_settings() if args.quick else Settings()
    if args.no_tidy3d:
        st.tidy3d = False
    if args.mesh_scale is not None:
        st.mesh_scale = args.mesh_scale
    if args.conv_scales is not None:
        st.conv_scales = tuple(args.conv_scales)
    if not any(abs(s - st.mesh_scale) < 1e-9 for s in st.conv_scales):
        # checked here, not after the convergence solves - production_mesh_bias needs the production level
        parser.error(f"the convergence scales {list(st.conv_scales)} must include the production mesh scale "
                     f"{st.mesh_scale} (pass --conv-scales with it)")
    if args.meep_pred_scale is not None:
        st.meep_pred_scale = args.meep_pred_scale
    if args.out:
        out_dir = Path(args.out)
    elif args.quick:
        out_dir = Path(tempfile.mkdtemp(prefix="mrm_modes_quick_"))
    else:
        out_dir = common.DATA_DIR
    common.log(f"output -> {out_dir}")
    if args.study in ("yes", "only"):
        bend_study(st, out_dir, meep=not args.no_meep)
    if args.study != "only":
        for name in args.xsec:
            extract_xsec(common.XSECS[name], st, out_dir)
    common.log("done")
    return out_dir


if __name__ == "__main__":
    main()
