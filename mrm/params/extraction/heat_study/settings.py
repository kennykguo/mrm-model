# Mesh sizes, convergence levels and frequency ranges for the requested study.
from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from mrm.params.extraction.heat_study.device import CROSS_R_UM


# extraction driver
# run settings of every stage (the defaults are the production run. assembly_quick_options is the test run).
@dataclass
class RunOptions:
    quick: bool = False
    scales: tuple = (2.0, 2.0 / np.sqrt(2), 1.0, 1.0 / np.sqrt(2))   # mesh-convergence levels (MeshSpec.scale)
    n_poles: int = 20                   # poles of the first common-pole fit (the fit ladder adds more)
    prod_scale: float = 1.0             # mesh level of the production models
    per_decade: float = 3.0             # Krylov shifts per decade
    n_per_level: int = 40               # time steps per dt level of the full-FEM step response
    step_error_estimate: bool = True    # second time-stepping run at twice the step (discretization error)
    cross_r: tuple = CROSS_R_UM         # cross distances, um
    polish: bool = True                 # variable-projection polish of the poles
    # 3-D stage mesh sizes at the rings, um.
    # the defaults reproduce the committed crosscheck_3d record (made under the earlier 3 GB cap).
    # Under the 6 GB heavy cap, (0.5, 0.35, 0.25) / 0.25 is estimated to fit (bank ~1.5 M tets, <= 5.4 GB. archive/docs/handoff/extract_thermal.md, "Memory cap").
    h3d_levels: tuple = (0.5, 0.35)
    h3d_bank: float = 0.4

    # the cheap settings of --quick (coarse meshes, few poles and distances, no step-error run).
    @classmethod
    def assembly_quick_options(
        cls: type[RunOptions],  # cls = settings type (1) - study settings class to construct - type type[RunOptions]
    ) -> (
        RunOptions  # return = settings (mixed units) - coarse study settings for fast verification - type RunOptions
    ):
        # Coarse sampling keeps the verification run short. Use the full study for production estimates.
        return cls(quick=True, scales=(2.5, 2.5 / np.sqrt(2)), prod_scale=2.5 / np.sqrt(2), n_poles=14,
                   per_decade=2.0, n_per_level=12,
                   step_error_estimate=False, cross_r=(20.0, 50.0, 100.0, 300.0, 1000.0, 2000.0), polish=True)
