# retired optical cache implementations

`retired_cached_approximations.py` is the complete pre-consolidation optics module.
keeping its original context permits numerical reproduction of its private cache calculations.
it is excluded from the installed `mrm` package. production never imports it.

production now uses the general two-direction field calculation for every ring.
this includes zero backscatter. no Airy/general implementation selector remains.
far-line hold, polynomial phase rotation, and incremental reference-phase rotation are retired.

exact coupler and loss-factor caching did not change the physical equations.
those helpers are archived because their separate Airy path is no longer used, not because caching
itself reduces accuracy. exact reuse of an identical final field evaluation remains in the engine.

physical coefficients, including the default backscatter setting, are unchanged.
reserved packed slots preserve layout compatibility. stale far-line headers fail explicitly.

`tests/verification/test_engine_adapter.py` imports this archive explicitly to compare the consolidated
calculation with the retired formulas and to preserve historical approximation checks.
