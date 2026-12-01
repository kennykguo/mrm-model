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


# resolve the waveform lookup-table API without importing its command-line module at package initialization.
def __getattr__(
    name: str,  # name = attribute (1) - waveform name requested by Python or an importer - type str scalar
) -> object:  # return = export (1) - lookup-table class, exception or function named by the caller - type object from the lookup-table module
    # importing on demand also lets python -m mrm.waveform.lut run the module once.
    if name in _LUT_NAMES:
        from mrm.waveform import lut
        # return the class or callable directly so its identity matches a direct import.
        return getattr(lut, name)
    # all other missing names follow normal module lookup behavior.
    raise AttributeError(f"module 'mrm.waveform' has no attribute {name!r}")
