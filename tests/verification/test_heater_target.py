"""Can the local heater fit reproduce the temperature signal the author specified?

Run .venv/bin/python -m pytest tests/verification/test_heater_target.py. The target and heat-path
implementations live in mrm/scenarios/heater_fit. These checks use independent calculations.
"""
from decimal import Decimal, localcontext

import numpy as np
import pytest

from mrm.scenarios import AggressorTarget, FosterResponse
from mrm.scenarios.calibrate import assembly_periodic_response_matrix, physics_foster_power_trace, solver_aggressor_power
from mrm.plant.heat.ramps import physics_integrated_unit_step


def test_a_closed_table_counts_the_return_to_its_start_and_owns_its_samples():
    """One kelvin in 0.9 s on the way up, then one kelvin in 0.1 s on the way down."""
    levels = np.array([300., 301.])
    target = AggressorTarget(units="temperature", form="table", period_s=1., table_t_s=[0, .9], table_k=levels)
    levels[:] = 500.
    np.testing.assert_allclose(target.physics_plotted_temperature([.9, .95, 1]), [301., 300.5, 300.])
    assert target.physics_peak_temperature_rate() == pytest.approx(10.)
    assert target.physics_mean_temperature_rate() == pytest.approx(2.)
    assert levels.flags.writeable and not target.table_k.flags.writeable


def test_instantaneous_temperature_steps_and_constant_targets_have_different_rates():
    edge = AggressorTarget(form="trapezoid", period_s=1., rise_s=0., high_s=.2, fall_s=.1, delta_k=1.)
    assert edge.physics_peak_temperature_rate() == np.inf
    assert edge.physics_mean_temperature_rate() == 2.
    constant = AggressorTarget(form="trapezoid", period_s=1., high_s=1., delta_k=1.)
    assert constant.physics_peak_temperature_rate() == constant.physics_mean_temperature_rate() == 0.


def test_one_shot_profiles_have_defined_temperatures_at_both_ends():
    sine = AggressorTarget(period_s=None, horizon_s=.2, t_max_k=305., delta_k=2.)
    np.testing.assert_allclose(sine.physics_plotted_temperature([-.1, 0., .1, .2, .3]), [305, 305, 303, 305, 305])
    tri = AggressorTarget(form="trapezoid", period_s=None, horizon_s=.2, t_low_k=300., delta_k=1., rise_s=.1, fall_s=.1)
    np.testing.assert_allclose(tri.physics_plotted_temperature([-.1, 0., .1, .2, .3]), [300, 300, 301, 300, 300])


def test_short_heat_pulse_matches_a_high_precision_integral():
    """A one-watt linear rise over 10 attoseconds gives about 5e-18 K for a 1 s, 1 K/W pole."""
    h = 1e-17
    pole = FosterResponse([1.], [1.])
    with localcontext() as context:
        context.prec = 85
        duration = Decimal.from_float(h)
        unit_ramp = duration + (-duration).exp() - 1
        expected = float(unit_ramp / duration)
    trace, _ = physics_foster_power_trace(pole, np.array([0., 1.]), h)
    assert trace[-1] == pytest.approx(expected, abs=0., rel=1e-14)
    assert physics_integrated_unit_step(h, 1.) == pytest.approx(float(unit_ramp), abs=0., rel=1e-14)


def test_thermal_path_keeps_the_measured_poles_when_the_input_is_edited():
    times = np.array([1.])
    pole = FosterResponse(times, [1.], info={"taus_s": [9.], "source": "fixture"})
    times[0] = 9.
    assert pole.packing_response_record()["taus_s"] == [1.]
    for invalid in ([], [float("inf")]):
        with pytest.raises(ValueError):
            FosterResponse(invalid, np.ones(len(invalid)))


def test_a_delayed_step_is_still_included_in_the_periodic_heater_fit():
    """The DC response of the delayed exponential is 1 K/W. A constant one-watt drive must recover it."""
    def delayed(t_s):
        return -np.expm1(-np.maximum(np.asarray(t_s) - 4., 0.))
    matrix, _ = assembly_periodic_response_matrix(delayed, period_s=1., n_knots=8)
    np.testing.assert_allclose(matrix @ np.ones(8), 1., rtol=0., atol=1e-9)


def test_zero_power_ceiling_preserves_the_missed_temperature_target():
    target = AggressorTarget(form="table", units="temperature", period_s=1., t_base_k=300.,
                             table_t_s=[0., .5], table_k=[300., 301.])
    fit = solver_aggressor_power(FosterResponse([1.], [1.]), target, n_knots=8, p_max_w=0.)
    np.testing.assert_equal(fit.power_w, np.zeros((1, 8)))
    assert fit.residual_max_k[0] == 1.


def test_callable_fit_records_identify_the_computed_response_instead_of_an_object_address():
    def thermal_path(gain):
        return lambda times: -gain * np.expm1(-np.asarray(times))
    target = AggressorTarget(form="table", units="temperature", period_s=None, horizon_s=1.,
                             t_base_k=300., table_t_s=[0., 1.], table_k=[300., 301.])
    def record(gain):
        return solver_aggressor_power(thermal_path(gain), target, n_knots=8).response_info[0]
    first, repeat, different = record(1.), record(1.), record(2.)
    assert first == repeat and first["matrix_sha256"] != different["matrix_sha256"]
    assert first["matrix_shape"] == [32, 8]
