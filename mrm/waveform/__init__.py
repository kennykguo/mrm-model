# resolve data-bit dynamics of one ring over a short time window.
# the control plant averages static optical powers at two data levels.
# waveform mode resolves the driver, junction RC, and photon lifetime instead.
# read patterns.py for bit patterns, driver.py for junction voltage, tcmt_time.py for optical field dynamics, and eye.py for end-to-end simulation and eye measurements.
# `RingTCMT.assembly_from_plant_params` and `DriverJunction.assembly_from_plant_params` build the same device as the control plant.
# `solver_ring_waveform` connects them.
# lut.py tabulates corrections to static averages in normalized coordinates.
# its exports load on first use, so running the LUT module does not import it twice.
# see docs/how-to/RERUN-A-SOLVER-STUDY.md for usage and model limits.
from mrm.waveform.driver import DriverJunction, JunctionRun
from mrm.waveform.patterns import helper_markov_bits, helper_pattern_densities, helper_prbs_bits
from mrm.waveform.eye import EyeMetrics, WaveformResult, physics_bandwidth_3db, physics_eo_bandwidth, physics_eo_response, physics_eye_metrics, solver_ring_waveform
from mrm.waveform.tcmt_time import RingTCMT, physics_closed_form_optical_response, physics_optical_response_from_rates, physics_port_powers

__all__ = [
    "RingTCMT", "physics_closed_form_optical_response", "physics_optical_response_from_rates", "physics_port_powers",
    "DriverJunction", "JunctionRun", "helper_prbs_bits", "helper_markov_bits", "helper_pattern_densities",
    "WaveformResult", "EyeMetrics", "solver_ring_waveform", "physics_eye_metrics", "physics_eo_response", "physics_eo_bandwidth", "physics_bandwidth_3db",
    "WaveformLUT", "LutDomainError", "assembly_waveform_lut", "io_load_lut", "helper_interpolate_lut_corrections", "helper_interpolate_lut_corrections_strict", "physics_lut_query_keys",
    "physics_normalized_node", "physics_normalized_mean_correction",
]

_LUT_NAMES = ("LutDomainError", "WaveformLUT", "assembly_waveform_lut", "io_load_lut", "helper_interpolate_lut_corrections", "helper_interpolate_lut_corrections_strict",
              "physics_lut_query_keys", "physics_normalized_mean_correction", "physics_normalized_node")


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
