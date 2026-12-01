# shared geometry, field solvers, and artifact I/O for offline optical extraction.
# follow the calculation in this order — XSECS selects a geometry, `indices` loads material indices, `build_mesh` creates the domain, `FemProblem.solve` returns modes, and `pick_mode` selects the required family.
# `ModeSol` computes field integrals.
# `write_artefact` saves results with a hash and sidecar.
# solver dependencies are imported only where needed.
# this is not runtime plant code.
# lengths inside the FEM use um.
# x points outward from the ring centre.
# y points
# upward, with y = 0 at the film bottom.
# fields use exp(+j w t - j beta s), so attenuation has Im(n_eff) < 0.
# reported power loss is positive for attenuation.
# `exact` maps Maxwell's equations to the curved guide with rho = 1 + x/R.
# it gives anisotropic eps and mu.
# `isotropic` retains femwell's approximate
# eps rho^2 and mu = 1 for comparison.
# a lateral absorbing PML uses a complex
# coordinate, including in rho.
# Tidy3D supplies a local independent comparison.
# geometry ranges are hypotheses, not measured process tolerances.
# material indices come from mrm.materials.
# see docs/ARCHITECTURE.md for artifact formats.
from __future__ import annotations

from mrm.params.extraction.mode_study.artifacts import (
    GEOMETRY_PROVENANCE_NOTE,
    _jsonable,
    geometry_input,
    load_artefact,
    log,
    materials_input,
    r_for_fsr_um,
    io_sha256_file,
    tool_versions,
    unranged_assumptions,
    write_artefact,
)
from mrm.params.extraction.mode_study.convergence import central_diff, richardson
from mrm.params.extraction.mode_study.fem import (
    FemProblem,
    _pml_stretch,
    install_fast_finder,
    make_coeff,
    pick_mode,
)
from mrm.params.extraction.mode_study.fields import ModeSol
from mrm.params.extraction.mode_study.geometry import (
    _GEOM_NOTE,
    DATA_DIR,
    FSR_DESIGN_HZ,
    LAM0_UM,
    MEEP_PYTHON,
    R_PDK_UM,
    ROOT,
    T_REF_C,
    XSECS,
    XSec,
    dn_dt,
    group_indices,
    indices,
    si_polygons,
)
from mrm.params.extraction.mode_study.mesh import (
    Domain,
    MeshSpec,
    build_mesh,
    region_material,
)
from mrm.params.extraction.mode_study.tidy3d import _grid_boundaries, tidy3d_mode
from mrm.units import C0

__all__ = [
    'C0', 'DATA_DIR', 'Domain', 'FSR_DESIGN_HZ', 'FemProblem', 'GEOMETRY_PROVENANCE_NOTE',
    'LAM0_UM', 'MEEP_PYTHON', 'MeshSpec', 'ModeSol', 'ROOT', 'R_PDK_UM', 'T_REF_C', 'XSECS', 'XSec',
    '_GEOM_NOTE', '_grid_boundaries', '_jsonable', '_pml_stretch', 'build_mesh', 'central_diff',
    'dn_dt', 'geometry_input', 'group_indices', 'indices', 'install_fast_finder', 'load_artefact',
    'log', 'make_coeff', 'materials_input', 'pick_mode', 'r_for_fsr_um', 'region_material',
    'richardson', 'io_sha256_file', 'si_polygons', 'tidy3d_mode', 'tool_versions',
    'unranged_assumptions', 'write_artefact',
]
