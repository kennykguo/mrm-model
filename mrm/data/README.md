# data

Stored inputs that the model reads at load time. Nothing here runs. The offline solvers in [params/extraction/](../params/extraction/README.md) write the files in `extracted/`, and [material_properties/](../material_properties/README.md) reads `materials.json`.

## Files

| File | What it holds |
| --- | --- |
| [materials.json](materials.json) | coefficients, valid ranges, uncertainties and sources for every material law: silicon, oxide and nitride index, thermo-optic slopes, expansion, thermal conductivity, carrier and detector constants |
| [extracted/](extracted/) | results of the offline optical and thermal solves, one family of files per study |

## `extracted/`

Each result has a `.json` with the numbers the model uses. Most also have a `.sidecar.json` that records the inputs, mesh, checks, tool versions and a hash of the data file. The thermal and waveform results keep their large arrays in a `.npz` next to the `.json`.

| Files | What they hold |
| --- | --- |
| `modes_rib160`, `modes_rib200`, `modes_strip400x200` | waveguide mode results for each cross-section: effective index $`n_\mathrm{eff}(\lambda)`$, group index $`n_g`$, its slope $`dn_g/d\lambda`$ and the free spectral range |
| `modes_decea2019` | the same mode solve on a published geometry, kept as a check against that paper |
| `modes_study_bend` | how much bending the waveguide shifts the mode index, compared across several solvers |
| `coupling_rib160`, `coupling_rib200`, `coupling_strip400x200` | bus to ring power coupling $`\kappa^2`$ against gap and wavelength for the through and drop couplers |
| `thermal_rom_<heater family>_<film nm>` | reduced thermal model for one heater family (`inring_noundercut`, `metal_above`, `silicide_undercut`) and silicon film thickness (160 or 200 nm). Every source to observer pair shares the same time constants $`\tau_k`$ and has its own residues $`r_k`$ in K/W, so a 1 W step gives $`\Delta T(t) = \sum_k r_k \left(1 - e^{-t/\tau_k}\right)`$ |
| `thermal_val8_imec` | the thermal solve compared with the published imec ring measurements used by the thermal validation targets (VAL-8a to VAL-8e) |
| `waveform_lut_nrz` | lookup table of how NRZ data changes one ring's mean stored energy and its through and drop modulation amplitude, relative to the static two-level average. Built and read by [waveform/](../waveform/README.md) |
