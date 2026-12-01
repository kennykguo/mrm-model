# archived steady-state TCMT

## why is this archived?

the control simulation uses the general steady-state field calculation in
[mrm/plant/optics.py](../../mrm/plant/optics.py). it includes the configured backscatter,
propagation loss, and both couplers without truncating the response to a few resonant modes.
the TCMT approximation provides no accuracy benefit for this calculation.

## what is kept here?

[tcmt.py](tcmt.py) preserves the per-line kernel, its derivatives, and the single-ring comparison API.
the kernel equations and operation order are unchanged. analytic and exact-model comparisons in
`tests/verification/test_optics.py` import this archive explicitly.
this directory is excluded from the installed `mrm` package and has no production import path.

from the repository root, use `from archive.optics.tcmt import ring_tcmt` for reference calculations.
`ring_scattering_matrix` supplies its four-port comparison matrix.

## what happens to existing settings?

`fidelity.optics_model` accepts `exact` only. a request for `tcmt` fails instead of silently changing models.
`ring.optics.tcmt_orders` and the compiled layout slots remain for saved-config and layout compatibility.
they do not select a production model. the compiled TCMT flag must be zero.

## is all TCMT archived?

no. `mrm/waveform/tcmt_time.py` models optical dynamics at the bit rate.
that separate time-domain calculation is still used for waveform analysis and correction tables.
the energy-decay-rate conversions also remain in the production code.

## retired cache path

[RETIRED_CACHES.md](RETIRED_CACHES.md) records the retired Airy cache, polynomial phase rotation, and far-line hold.
