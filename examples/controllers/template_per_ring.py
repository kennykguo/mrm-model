"""Template: a scalar per-ring algorithm vectorized by the PerRing adapter.

``PerRing(factory)`` builds one instance per (world b, ring n) at reset; each instance sees a RingObservation where
(B, N) channels are scalars and the monitor sample block is trimmed to its valid samples. Write the algorithm as if
there were one ring. Slower than a vectorized controller (a Python call per ring and step), fine for prototyping.

The example is a perturb-and-observe peak seeker in ~30 lines; the full version with fall-off recovery is
``mrm/control/baselines/extremum_seeking.py`` (ExtremumSeekingPO). Remember: under strong self-heating the ring is
bistable and the peak sits next to the fold, so a peak seeker falls off it repeatedly (measured in
tests/verification/test_ctrl_a_es.py).
"""
from __future__ import annotations

from functools import partial

import numpy as np

from mrm.control.api import PerRing, RingContext, RingObservation


class PerturbObserveRing:
    """Dwell at u, u + d, u - d (settle then average), move to the best of the three."""

    # store the probe size and dwell lengths and start an empty probe round.
    def __init__(
        self: PerturbObserveRing,  # self = ring (mixed units) - centre heater code and probe sums for one ring - type PerturbObserveRing
        ctx: RingContext,  # ctx = context (1) - spec, world index and ring index of this instance, unused by this example - type RingContext
        delta_codes: int = 16,  # delta_codes = d (heater codes) - probe distance above and below the centre code - type int
        settle: int = 4,  # settle = settle (steps) - steps discarded after each heater change - type int
        avg: int = 4,  # avg = avg (steps) - steps averaged at each probe level - type int
    ) -> None:  # return = None - stores the settings and the empty round on self - type None
        self.delta_codes = int(delta_codes)
        self.settle = int(settle)
        self.avg = int(avg)
        # the centre code is unknown until the first observation supplies the applied heater code.
        self.center_code = None
        self.round_step = 0
        self.probe_sums = [0.0, 0.0, 0.0]

    # PerRing calls step(robs) by name once per controller step - add this step's reading to the current probe and return the heater code.
    def step(
        self: PerturbObserveRing,  # self = ring (mixed units) - centre heater code and probe sums for one ring - type PerturbObserveRing
        robs: RingObservation,  # robs = sample (mixed units) - sensor readings and sample flags for one ring in one world - type RingObservation
    ) -> dict[str, int]:  # return = commands (heater codes) - the heater code of the current probe level under "tx.heater" - type dict[str, int]
        # start from the heater code already applied to the device.
        if self.center_code is None:
            self.center_code = int(robs.sensors["tx.heater.applied"])
        samples = np.asarray(robs.sensors["tx.monitor.samples"], dtype=float)
        probe_offsets = (0, self.delta_codes, -self.delta_codes)
        # a round has three dwells - centre, centre + d, centre - d - of settle + avg steps each.
        dwell = self.settle + self.avg
        probe, step_in_dwell = divmod(self.round_step, dwell)
        # the monitor is still moving during the settle steps, so only later samples count.
        if samples.size and step_in_dwell >= self.settle:
            self.probe_sums[probe] += samples.mean()
        self.round_step += 1
        # after the third dwell, move the centre to the probe level with the largest monitor sum.
        if self.round_step == 3 * dwell:
            best = int(np.argmax(self.probe_sums))
            self.center_code += probe_offsets[best]
            self.round_step = 0
            self.probe_sums = [0.0, 0.0, 0.0]
        # command the probe level of the step that comes next.
        probe = self.round_step // dwell
        return {"tx.heater": int(self.center_code + probe_offsets[probe])}


# a Controller for mrm.sim.runner.physics_run_scenario(..., controller=assembly_po_controller()).
def assembly_po_controller(
    delta_codes: int = 16,  # delta_codes = d (heater codes) - probe distance above and below the centre code - type int
    settle: int = 4,  # settle = settle (steps) - steps discarded after each heater change - type int
    avg: int = 4,  # avg = avg (steps) - steps averaged at each probe level - type int
) -> PerRing:  # return = controller (mixed units) - one PerturbObserveRing per world and ring behind the vectorized interface - type PerRing
    # PerRing calls the factory with a RingContext, so the settings are bound here.
    return PerRing(
        partial(PerturbObserveRing, delta_codes=delta_codes, settle=settle, avg=avg),
        name="template_po",
    )
