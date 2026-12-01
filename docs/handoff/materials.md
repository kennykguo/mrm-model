# Where do the material properties come from?

The model's material table stores coefficients, units, source information and the temperature or wavelength ranges over which the source applies. The material functions evaluate those relations. The optical and thermal solvers use them when predicting fields and heat flow for an assumed device. A solver output therefore inherits uncertainty in the material properties as well as in the geometry. [Coefficient table](../../mrm/data/materials.json) · [Material functions](../../mrm/material_properties/) · [Literature and corrections](../research/02_materials.md)

A concrete example is the thermal conductivity of silicon. The thermal solver distinguishes the thin device film from the thick substrate. Check the film thickness, temperature and source range before comparing two heater studies. A range warning identifies an evaluation outside the underlying source data. The solver sidecar records the materials data used for that run. [Thermal relations](../../mrm/material_properties/thermal.py) · [Thermal study](extract_thermal.md)

Run `.venv/bin/python -m pytest -q tests/verification/test_materials.py` to check the material functions. The [original materials review](../../archive/docs/handoff/materials.md) records numerical examples, uncertainty estimates and which solvers used each property.
