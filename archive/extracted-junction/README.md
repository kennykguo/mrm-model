# extracted junction study

This archive preserves a device simulation of a PN junction in a 160 nm silicon rib with an assumed doping profile and geometry. The resulting voltage table is a solver prediction. The active plant uses the analytic depletion law and CAL-5 fits its ring-level tuning efficiency.

| what to inspect | file |
| --- | --- |
| physical assumptions, solver settings, convergence and limitations | [original study notes](docs/handoff/extract_junction.md) |
| device solver | [junction.py](mrm/extraction/junction.py) |
| predicted voltage response and provenance | [data](mrm/data/extracted/junction_rib160.json) · [sidecar](mrm/data/extracted/junction_rib160.sidecar.json) |
| original checks | [verification tests](tests/verification/test_extraction_junction.py) · [device-solver smoke test](docs/research/05_tools_smoke/t04_devsim_lateral_pn.py) |
| calibration under the two assumed measurement powers | [archived fit results](calibration.json) |

## how to recover the old integration

The standalone files retain their former paths inside this directory. The [restoration patch](restore.patch.gz) preserves the removed simulator, configuration and calibration code, along with the original documentary references and artifact metadata. It applies to the commit that archived this study.

In a separate checkout at the matching revision, run `gzip -dc archive/extracted-junction/restore.patch.gz | git apply --check` before applying the patch. Copy the archived `mrm/`, `tests/` and `docs/` trees to the same paths at the repository root. Rebuild the generated parameter and variable maps when restoring. The historical tests expect the restored integration and its extraction dependencies.
