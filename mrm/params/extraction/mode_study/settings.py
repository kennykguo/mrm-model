# Choose cross-section studies, mesh sizes and comparison settings.
from __future__ import annotations

from dataclasses import dataclass

from mrm.params.extraction import common

SCHEMA = "modes/1"                              # schema of modes_<xsec>.json
SCHEMA_STUDY = "modes_bend_study/1"             # schema of modes_study_bend.json
T_LIST_C = (0.0, 25.0, 50.0, 75.0, 105.0, 125.0)   # temperatures of the thermal sweep, C
LAM_GRID_NM = tuple(range(1260, 1361, 10))      # wavelengths of the n_eff(lambda) sweep, nm
# the quantities of the mesh-convergence series (each gets a Richardson extrapolation)
CONV_QUANTITIES = ("n_eff_straight", "n_eff_bent", "n_eff_bent_isotropic", "n_g_bent", "dneff_dt_bent", "w_si_pert")
# how r_ref is chosen - the text is saved in the sidecar
R_REF_RULE = "self-consistent with fsr_design_thz: c / (2 pi r_ref n_g,bent(r_ref)) = FSR"
R_REF_RULE_DECEA = ("fixed at the centreline of the printed 10 um outer radius (10 um - width/2 = 9.15 um); "
                    "fsr_design_thz is not used for this cross-section")


# numerical settings saved with each extraction.
# mesh sizes scale from a 10 nm core mesh.
# finite-difference steps use um, K, or dimensionless refractive index.
# `assembly_quick_settings` reduces the work for checks.
@dataclass
class Settings:
    quick: bool = False
    mesh_scale: float = 1.5                 # production mesh - h_core = 10 nm x scale (15 nm), slab 30 nm
    conv_scales: tuple = (3.0, 2.0, 1.5, 1.0)   # mesh scales of the convergence series (must include mesh_scale)
    # the production mesh was chosen for a former 3 GB memory cap.
    # a finer alternative fits the 6 GB heavy cap — --mesh-scale 1.0 --conv-scales 2.0 1.4142 1.0 0.7071.
    # see archive/docs/handoff/extract_modes.md for measured memory use and production bias.
    lam_grid_nm: tuple = LAM_GRID_NM
    t_list_c: tuple = T_LIST_C
    dlam_um: float = 0.002                  # FD step for n_g, um (with one Richardson step h, h/2)
    dt_k: float = 2.5                       # FD step for dn_eff/dT, K
    dn_idx: float = 1e-3                    # FD step of the material indices for the index weights
    jac_steps_nm: tuple = (("width_nm", 10.0), ("film_nm", 5.0), ("slab_nm", 10.0))   # Jacobian steps, nm
    tidy3d: bool = True                     # run the Tidy3D cross-check
    tidy3d_dl: tuple = (0.010, 0.005, 0.0025)   # Tidy3D grid steps, um
    pml: bool = True                        # compute the radiation loss with the PML
    families: bool = True                   # solve the TM0 and TE1 families
    alt_radius_um: float = common.R_PDK_UM  # second radius for the alt_radius block, um (the GF PDK radius)
    # FEM mesh scale of meep_check's predictions of the cylindrical-Meep resonance.
    # the first design used 0.7071 (7.07 nm) - it was set to 1.0 after a light job hit its 1.5 GB cap.
    # the effect is about 0.005 nm against the +-0.23 nm Meep uncertainty (archive/docs/handoff/extract_modes.md, "Memory cap") - 0.7071 fits the 6 GB heavy cap.
    meep_pred_scale: float = 1.0

    # coarse settings for --quick (tests) — coarse mesh, few points, no Tidy3D, PML or mode families.
    @classmethod
    def assembly_quick_settings(
        cls: type[Settings],  # cls = settings type (1) - study settings class to construct - type type[Settings]
    ) -> (
        Settings  # return = settings (mixed units) - coarse study settings for fast verification - type Settings
    ):
        # Coarse sampling keeps the verification run short. Use the full study for production estimates.
        return cls(quick=True, mesh_scale=3.0, conv_scales=(4.0, 3.5, 3.0), lam_grid_nm=(1260, 1310, 1360),
                   t_list_c=(25.0, 105.0), jac_steps_nm=(("width_nm", 10.0),), tidy3d=False, pml=False,
                   families=False)
