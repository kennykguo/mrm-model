# Which optical values came from a field solver?

The G26 preset uses saved tables for an assumed rib waveguide. A mode calculation supplies its effective and group indices and its change in resonance wavelength with temperature. A separate coupling study estimates how much light transfers between waveguides and how that transfer changes when a gap changes. During an experiment the parameter loader reads the indicated table and checks its checksum. A new Monte Carlo world can draw a different geometry and use the saved sensitivities. [Device preset](../../mrm/params/presets/g26.yaml) · [Mode table](../../mrm/data/extracted/modes_rib160.json) · [Coupler table](../../mrm/data/extracted/coupling_rib160.json)

For example, the rib160 table gives about 65.075 pm/K at 25 °C. This is a calculation for a specified cross-section. It inherits uncertainty in that geometry and the material indices. The separate Meep study estimated the resonance of an isolated ring. Its grid changed the predicted wavelength by several nanometres. The short field history could not resolve an accurate radiation quality factor. [Evidence guide](../guide/evidence/main.pdf) · [Meep grid study](../research/05_tools.md)

## Repeat one mode calculation

From the repository root, with the extraction dependencies installed, run a coarse mesh of the 400 × 200 nm strip cross-section. This uses a different geometry from the nominal G26 rib. Inspect the JSON for wavelengths, temperatures and values. The sidecar identifies the inputs and calculations that produced them. [Cross-section choices](../../mrm/params/extraction/mode_study/geometry.py) · [Mode solver](../../mrm/params/extraction/mode_study/fem.py)

```sh
.venv/bin/python tools/memguard.py --heavy -- .venv/bin/python -m mrm.params.extraction.modes \
  --quick --study no --xsec strip400x200 --out runs/mode-check
```

The command writes `modes_strip400x200.json` and `modes_strip400x200.sidecar.json` in `runs/mode-check/`. To check the saved results from every shipped geometry, run `.venv/bin/python -m pytest -q tests/verification/test_extraction_modes.py -m 'not slow'`. The original study records changes with mesh resolution, the assumed dimensions, the separate solver comparisons and missing measurements. [Detailed optical study](../../archive/docs/handoff/extract_modes.md) · [Geometry and numerical checks](../../tests/verification/test_extraction_modes.py)
