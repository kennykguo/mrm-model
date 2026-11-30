# resolve data-bit dynamics of one ring over a short time window.
# the control plant averages static optical powers at two data levels.
# waveform mode resolves the driver, junction RC, and photon lifetime instead.
# read driver.py for bit patterns and junction voltage, tcmt_time.py for optical field dynamics, and eye.py for end-to-end simulation and eye measurements.
# `RingTCMT.from_plant_params` and `DriverJunction.from_plant_params` build the same device as the control plant.
# `simulate` connects them.
# lut.py tabulates corrections to static averages in normalized coordinates.
# its exports load on first use, so running the LUT module does not import it twice.
# see docs/handoff/waveform.md for usage and model limits.
from mrm.waveform.driver import DriverJunction, JunctionRun, markov_bits, pattern_stats, prbs
from mrm.waveform.eye import EyeMetrics, WaveformResult, bandwidth_3db, eo_bandwidth, eo_response, eye_metrics, simulate
from mrm.waveform.tcmt_time import RingTCMT, h_opt_closed_form, optical_response_rates, port_powers

__all__ = [
    "RingTCMT", "h_opt_closed_form", "optical_response_rates", "port_powers",
    "DriverJunction", "JunctionRun", "prbs", "markov_bits", "pattern_stats",
    "WaveformResult", "EyeMetrics", "simulate", "eye_metrics", "eo_response", "eo_bandwidth", "bandwidth_3db",
    "WaveformLUT", "LutDomainError", "build_lut", "load_lut", "lut_eval_nb", "lut_eval_strict_nb", "lut_query_nb",
    "normalized_node", "normalized_correction",
]

_LUT_NAMES = ("LutDomainError", "WaveformLUT", "build_lut", "load_lut", "lut_eval_nb", "lut_eval_strict_nb",
              "lut_query_nb", "normalized_correction", "normalized_node")


def __getattr__(name):
    # the LUT names are imported on first use (PEP 562), so `python -m mrm.waveform.lut` does not import lut.py twice (once as a package member, once as __main__)
    if name in _LUT_NAMES:
        from mrm.waveform import lut
        return getattr(lut, name)
    raise AttributeError(f"module 'mrm.waveform' has no attribute {name!r}")
