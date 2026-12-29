from __future__ import annotations

from dataclasses import dataclass

from mrm.control.baselines.ramp_acquire import RampParams


# extend RampParams with assignment, mapping, supply, and verification choices.
# policy is fixed, cyclic, or any.
# remapping requires controller ownership of tx.assignment.
# map_w_max defaults to 0.85.
# maps request L+2 events so helper_drop_first_resonance can omit a captured-start landing.
# nominal lightmatter_2026_eight_ring_transmitter needs about 0.68–0.75 drive for one FSR plus two crossings.
# map_dw defaults to nominal linewidth/2.5 or 0.006.
# supply_margin scales usable nominal supply limits.
# excess_code_frac/excess_steps trigger the TRACK power test.
# verify_height_frac compares mapped and acquired peak heights.
# window_frac sets acquisition-window fraction of local event spacing.
# start_delay_s waits from the first observation after reset.
# w_min_target defaults to zero.
# a positive floor buys heater headroom by choosing a higher order, as in PAT-1 [0050], but can make tight-supply assignments impossible.
# three nominal linewidths, about 0.045 drive, prevented placing three rings in the 0.10 A barrel-shift test.
# keep that floor disabled by default.
# online lower-power rotation does not apply it.
# these margins, thresholds, and windows are supervisor design hyperparameters.
@dataclass
class WdmParams(RampParams):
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
