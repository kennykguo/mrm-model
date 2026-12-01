from __future__ import annotations

from dataclasses import dataclass

from mrm.control.baselines.ramp_acquire import RampParams


@dataclass
class WdmParams(RampParams):
    """:class:`RampParams` (per-ring acquisition and lock) plus the supervisor's settings (module docstring).

    policy: fixed | cyclic | any (cyclic and any need tx.assignment bound to the controller); map_w_max: top of the
    map sweep (drive units): a map records L + 2 resonances (the first is left out of the line fit, being often a
    landing from a state captured at the sweep start), so it must pass one FSR plus two resonances (0.68-0.75 at
    g26 nominal; 0.85 by default); map_dw: map sweep step (None: fwhm_w / 2.5 from the nominal linewidth, else
    0.006); supply_margin: usable fraction of the nominal supply limits; excess_code_frac,
    excess_steps: PAT-1 "excessive power" test in TRACK; verify_height_frac: wrong-line test of an acquired peak
    against its mapped height; window_frac: half-width of the acquisition window above the target resonance, as a
    fraction of the local resonance spacing; start_delay_s: wait before the map (laser turn-on), counted from the
    first step after a reset; w_min_target: lowest drive a lock target may have (0, off, by default). PAT-1 [0050]
    keeps heater headroom so the heater can back off when the chip warms (a target at w ~ 0 is often a partial lock:
    its peak below w = 0), which a positive floor (e.g. 3 nominal linewidths, ~0.045 at g26) buys by taking such a
    line one order up; but under a tight supply the lowest-power map IS the one at w ~ 0 (the 0.10 A barrel shift of
    tests/verification/test_ctrl_b_wdm_slow.py: with a 0.045 floor three rings could not be placed), so it is off.
    The online PAT-1 rotation (towards lower power) never applies it.
    """
    policy: str = "cyclic"
    map_w_max: float = 0.85
    map_dw: float | None = None
    supply_margin: float = 0.95
    excess_code_frac: float = 0.97
    excess_steps: int = 200
    verify_height_frac: float = 0.5
    window_frac: float = 0.5
    start_delay_s: float = 100e-6
    w_min_target: float = 0.0
