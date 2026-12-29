# shared geometry, field solvers, and artifact I/O for offline optical extraction.
# follow the calculation in this order — XSECS selects a geometry, `physics_material_indices` loads material indices, `assembly_mesh` creates the domain, `FemProblem.solver_modes` returns modes, and `helper_pick_mode` selects the required family.
# `ModeSol` computes field integrals.
# `io_write_artefact` saves results with a hash and sidecar.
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
# see docs/reference/ARCHITECTURE.md for artifact formats.
from __future__ import annotations

from mrm.params.extraction.mode_study.artifacts import (
    GEOMETRY_PROVENANCE_NOTE,
    _helper_jsonable,
    packing_geometry_input,
    io_load_artefact,
    io_log_progress,
    packing_materials_input,
    physics_radius_for_fsr_um,
    io_sha256_file,
    helper_tool_versions,
    packing_unranged_assumptions,
    io_write_artefact,
)
from mrm.params.extraction.mode_study.convergence import physics_central_difference, validation_richardson_extrapolation
from mrm.params.extraction.mode_study.fem import (
    FemProblem,
    _physics_pml_stretch,
    helper_install_fast_finder,
    assembly_material_tensor_function,
    helper_pick_mode,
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
    physics_material_thermo_optic_slopes,
    physics_material_group_indices,
    physics_material_indices,
    assembly_si_polygon,
)
from mrm.params.extraction.mode_study.mesh import (
    Domain,
    MeshSpec,
    assembly_mesh,
    helper_region_material,
)
from mrm.params.extraction.mode_study.tidy3d import _assembly_grid_boundaries, solver_tidy3d_mode
from mrm.units import C0

__all__ = [
    'C0', 'DATA_DIR', 'Domain', 'FSR_DESIGN_HZ', 'FemProblem', 'GEOMETRY_PROVENANCE_NOTE',
    'LAM0_UM', 'MEEP_PYTHON', 'MeshSpec', 'ModeSol', 'ROOT', 'R_PDK_UM', 'T_REF_C', 'XSECS', 'XSec',
    '_GEOM_NOTE', '_assembly_grid_boundaries', '_helper_jsonable', '_physics_pml_stretch', 'assembly_mesh', 'physics_central_difference',
    'physics_material_thermo_optic_slopes', 'packing_geometry_input', 'physics_material_group_indices', 'physics_material_indices', 'helper_install_fast_finder', 'io_load_artefact',
    'io_log_progress', 'assembly_material_tensor_function', 'packing_materials_input', 'helper_pick_mode', 'physics_radius_for_fsr_um', 'helper_region_material',
    'validation_richardson_extrapolation', 'io_sha256_file', 'assembly_si_polygon', 'solver_tidy3d_mode', 'helper_tool_versions',
    'packing_unranged_assumptions', 'io_write_artefact',
]
