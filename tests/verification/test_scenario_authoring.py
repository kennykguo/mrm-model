"""Do the ring, line, waveform and timestamp selected by an experiment reach the physical input?

Run from the repository root with .venv/bin/python -m pytest tests/verification/test_scenario_authoring.py.
The named disturbances live in mrm/scenarios/disturbances. The scenario compiler builds the per-tick inputs.
"""
import numpy as np
import pytest

from mrm import scenarios
from mrm.scenarios import generators


def test_laser_switches_at_the_same_time_follow_the_order_in_the_experiment():
    """At 1 ms the final command switches line 0 off. Line 1 stays on throughout."""
    sc = scenarios.assembly_named_scenario("line_enable", events=[
        (.001, 0, True), (.001, 0, False), (.002, 0, True),
    ])
    frame = sc.assembly_scenario_record(dt_s=.001, ticks=[0, 1, 2], n_rings=1, n_lines=2)
    np.testing.assert_equal(frame.signals["laser.line_enable"][:, 0, :], [[1, 1], [0, 1], [1, 1]])
    with pytest.raises(scenarios.ScenarioError, match="true or false"):
        scenarios.assembly_named_scenario("line_enable", events=[(.001, 0, "false")])


def test_a_heater_target_cannot_round_a_fractional_victim_to_another_ring():
    with pytest.raises(scenarios.ScenarioError, match="integer index"):
        scenarios.assembly_scenario_from_config({"scenario.target": {"trajectory": "a1", "victim_ring": 1.9}})


@pytest.mark.parametrize(("name", "options"), [
    ("squelch", {"residual_swing": 1.5}),
    ("traffic", {"ones_density": -0.25}),
    ("laser_failover", {"gap_s": -0.005}),
    ("soak", {"n_cycles": 2.5}),
    ("connector_remate", {"dark_s": -0.01}),
    ("bias_ripple", {"freq_hz": 0}),
    ("xpu_power_step", {"t_peak_rate_s": 0}),
])
def test_named_disturbances_report_invalid_physical_inputs(name, options):
    """Reject settings that otherwise get clipped, ignored, or used as a zero divisor."""
    with pytest.raises(scenarios.ScenarioError):
        scenarios.assembly_named_scenario(name, **options)


def test_a_fractional_edge_late_in_a_soak_stays_after_the_previous_sample():
    """At 100,000 s a disturbance one sixteenth of a tick after the sample keeps its position on a 1 µs grid."""
    tick, dt_s = 100_000_000_000, 1e-6
    onset_s = (tick + .0625) * dt_s
    step = generators.assembly_step("data.swing_scale", onset_s, -.5)
    table = generators.assembly_linear_table("data.swing_scale", [0, onset_s, onset_s], [1, 1, .5], absolute=True)
    for waveform in (step, table):
        frame = scenarios.Scenario("late", components=(waveform,)).assembly_scenario_record(
            dt_s=dt_s, ticks=[tick, tick + 1], n_rings=1)
        np.testing.assert_equal(frame.signals["data.swing_scale"][:, 0, 0], [1, .5])


def test_one_absolute_bias_waveform_cannot_be_applied_twice_to_the_same_ring():
    """A repeated reference to the same 1.5 V command must never become a 3 V drive."""
    bias = generators.assembly_constant("tx.bias_v", 1.5, absolute=True, elements=[0])
    with pytest.raises(scenarios.ScenarioError, match="one absolute definition"):
        scenarios.Scenario("twice", components=(bias, bias)).assembly_scenario_arrays(dt_s=1e-6, n_rings=1, n_lines=1)
