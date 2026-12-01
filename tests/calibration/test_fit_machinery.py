"""Test the fitting machinery of mrm.calibration on small problems with a known answer (fast; marker ``calibration``).

Read this first. Each test builds a core.Problem from one or two real calibration targets and a made-up prediction
(for example a straight line), so the best fit, the profile interval and the chi2 are known in closed form. The
tests cover the least-squares fit, the profile likelihood (and when it is open), the Birge-ratio widening of a poor
fit, the residuals of interval, set and curve targets, log parameters, the half-prior rule, hypothesis comparison,
held parameters, the common-mode covariance and the prediction cache.
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from mrm.calibration.profiles import helper_prior_width_fraction, solver_parameter_profile
from mrm.calibration import core, fit_problem
from mrm.validation import targets_io

pytestmark = pytest.mark.calibration

TARGETS = core.io_calibration_targets()        # target id -> calibration target (calibration.yaml)


def _linear_problem(slope: float = 2.0, offset: float = 1.0, lo: float = 0.0, hi: float = 10.0) -> core.Problem:
    """CAL-7 (7.6 +- 0.1 nm) predicted as offset + slope * x: the answer is x = (7.6 - offset) / slope and the 95 %
    profile half-width 1.96 sigma / slope."""
    t7 = TARGETS["CAL-7"]
    par = core.Param("x", None, lo, hi, 5.0, prior_source="test")
    return core.Problem(group="test", hypothesis="linear", params=[par], targets=[t7],
                        predict=lambda th: {"CAL-7": offset + slope * th["x"]})


def test_only_the_calibration_role_is_read():
    """The calibration package reads no held-out (validation or bounds) file, and every target it loads has the
    calibration role (the same scan as tests/verification)."""
    assert targets_io.validation_calibration_isolation(targets_io.CALIBRATION_DIR) == []
    assert all(t.role == "calibration" for t in TARGETS.values())


def test_least_squares_and_profile_recover_a_linear_parameter():
    p = _linear_problem()
    fr = core.solver_fit_parameters(p)
    assert fr.theta["x"] == pytest.approx(3.3, abs=1e-5)
    assert fr.chi2 < 1e-8
    pr = solver_parameter_profile(p, fr, "x", n_grid=11)
    half = math.sqrt(core.DCHI2_95) * 0.1 / 2.0
    assert pr.interval[0] == pytest.approx(3.3 - half, abs=2e-3)
    assert pr.interval[1] == pytest.approx(3.3 + half, abs=2e-3)
    assert pr.unique and not pr.open_lo and not pr.open_hi
    assert pr.width_frac == pytest.approx(2 * half / 10.0, rel=1e-2)
    assert pr.half_prior_ok


def test_profile_is_open_when_the_data_do_not_constrain_the_parameter():
    p = _linear_problem(slope=1e-4, offset=7.6)
    fr = core.solver_fit_parameters(p)
    pr = solver_parameter_profile(p, fr, "x", n_grid=7)
    assert pr.open_lo and pr.open_hi and not pr.unique
    assert pr.width_frac == pytest.approx(1.0)


def test_birge_ratio_widens_the_interval_of_a_poor_fit():
    """Two inconsistent data on one parameter: chi2_min / dof > 1 widens the interval by sqrt(birge2)."""
    t4 = TARGETS["CAL-4"]
    y = np.asarray(t4.value["y"])
    par = core.Param("s", None, 0.5, 2.0, 1.0)
    pred = lambda th: {"CAL-4": (y * th["s"] + np.where(np.arange(y.size) % 2, 0.3, -0.3)).tolist()}  # noqa: E731
    p = core.Problem(group="test", hypothesis="misfit", params=[par], targets=[t4], predict=pred)
    fr = core.solver_fit_parameters(p)
    assert fr.birge2 > 1.0
    pr = solver_parameter_profile(p, fr, "s", n_grid=9)
    w = pr.interval[1] - pr.interval[0]
    w_raw = pr.interval_raw[1] - pr.interval_raw[0]
    assert w == pytest.approx(w_raw * math.sqrt(fr.birge2), rel=0.05)


def test_interval_target_without_sigma_is_a_flat_likelihood():
    t1 = TARGETS["CAL-1"]
    assert np.all(core.validation_target_residuals(t1, 3850.0) == 0.0)
    assert np.all(core.validation_target_residuals(t1, 3500.0) == 0.0)
    r_out = core.validation_target_residuals(t1, 3400.0)
    assert r_out[0] < -10.0                       # 100 below the edge, a 3.5-unit wall per unit of residual


def test_set_and_curve_residuals_use_each_point_sigma():
    t9b = TARGETS["CAL-9b"]
    r = core.validation_target_residuals(t9b, {"at_code_maxima": 7700.0, "at_code_minima": 9100.0})
    assert sorted(np.round(np.abs(r), 6).tolist()) == [1.0, 1.0]
    t4 = TARGETS["CAL-4"]
    y = np.asarray(t4.value["y"]) + np.asarray(t4.sigma)
    assert np.allclose(core.validation_target_residuals(t4, y.tolist()), 1.0)


def test_log_parameter_and_half_prior_in_log_coordinates():
    par = core.Param("g", None, 0.5, 2.0, 1.0, log=True)
    assert par.helper_parameter_value(par.helper_fit_coordinate(0.8)) == pytest.approx(0.8)
    assert helper_prior_width_fraction(par, [0.5, 1.0]) == pytest.approx(0.5)
    assert helper_prior_width_fraction(par, [0.7, 1.4]) == pytest.approx(0.5)


def test_hypothesis_likelihood_ratios():
    a = core.solver_fit_parameters(_linear_problem())
    b = core.solver_fit_parameters(_linear_problem(slope=2.0, offset=1.0, lo=4.0, hi=10.0))   # constrained away from the optimum
    cmp = core.validation_compare_hypotheses("test", [a, b])
    assert cmp.best == a.hypothesis or a.chi2 <= b.chi2
    row = next(r for r in cmp.rows if r["chi2"] == b.chi2)
    assert row["likelihood_ratio"] == pytest.approx(math.exp(-0.5 * (b.chi2 - a.chi2)))


def test_restrict_holds_parameters():
    p = _linear_problem()
    two = core.Problem(group="t", hypothesis="h", params=p.params + [core.Param("y", None, -1, 1, 0.0)],
                       targets=p.targets, predict=lambda th: {"CAL-7": 1.0 + 2.0 * th["x"] + th["y"]})
    r = core.assembly_conditional_problem(two, {"y": 0.5})
    fr = core.solver_fit_parameters(r)
    assert set(fr.theta) == {"x"}
    assert fr.theta["x"] == pytest.approx(3.05, abs=1e-5)


def test_common_mode_covariance_whitening():
    """CAL-4's shifts share one read-off error: the whitened residuals give the correlated chi2 d' C^-1 d, a common
    offset of all points costs much less than the same offset on one point, and without it the residuals are the
    independent ones."""
    t4 = TARGETS["CAL-4"]
    y = np.asarray(t4.value["y"])
    s = np.asarray(t4.sigma)
    c = 0.025
    cov = np.full((y.size, y.size), c ** 2)
    np.fill_diagonal(cov, s ** 2)
    d = np.random.default_rng(1).normal(0.0, 0.05, y.size)
    w = core.validation_target_residuals(t4, (y + d).tolist(), common_sigma=c)
    assert float(w @ w) == pytest.approx(float(d @ np.linalg.solve(cov, d)), rel=1e-10)
    common = core.validation_target_residuals(t4, (y + 0.04).tolist(), common_sigma=c)
    one = core.validation_target_residuals(t4, (y + np.eye(y.size)[5] * 0.04 * math.sqrt(y.size)).tolist(), common_sigma=c)
    assert float(common @ common) < 0.5 * float(one @ one)
    assert np.allclose(core.validation_target_residuals(t4, (y + s).tolist()), 1.0)
    p = core.Problem(group="t", hypothesis="h", params=[core.Param("a", None, -1.0, 1.0, 0.0)], targets=[t4],
                     predict=lambda th: {"CAL-4": (y + th["a"]).tolist()}, common_sigma={"CAL-4": c})
    assert core.assembly_conditional_problem(p, {}).common_sigma == {"CAL-4": c}
    assert p.validation_chi_squared({"a": 0.04}) == pytest.approx(float(common @ common))


def test_half_prior_uses_the_declared_width_when_the_prior_is_widened():
    """A fit prior that widens a leaf's declared range never makes the half-prior rule easier to meet."""
    par = core.Param("r", None, 35.0, 58.0, 45.0, declared_range=(42.0, 58.0))
    assert helper_prior_width_fraction(par, [39.0, 43.0]) == pytest.approx(4.0 / 16.0)
    assert helper_prior_width_fraction(core.Param("r", None, 35.0, 58.0, 45.0), [39.0, 43.0]) == pytest.approx(4.0 / 23.0)


def test_prediction_cache_returns_the_new_prediction_when_it_clears(monkeypatch):
    """The prediction cache is cleared when it holds more than _CACHE_MAX_ENTRIES entries. The evaluation that
    fills it past the limit still returns its own prediction (it raised KeyError: the clear removed it)."""
    monkeypatch.setattr(fit_problem, "_CACHE_MAX_ENTRIES", 3)
    p = _linear_problem()
    for i in range(10):
        assert p.cache_fit_predictions({"x": float(i)}) == {"CAL-7": 1.0 + 2.0 * i}
    assert p.n_evals == 10
    assert len(p._cache) <= 3


def test_missing_interval_prediction_cannot_fit_or_pass():
    target = TARGETS["CAL-1"]
    checked = core.validation_target_residuals(target, [3850, np.nan, np.inf])
    assert checked[0] == 0
    assert np.all(np.isfinite(checked[1:])) and np.all(checked[1:] >= 100)
    assert not targets_io.validation_score_prediction(target, np.nan).passed


def test_missing_curve_points_keep_the_measured_covariance():
    target = TARGETS["CAL-4"]
    observed = np.asarray(target.value["y"])
    sigma = np.asarray(target.sigma)
    difference = np.linspace(-0.03, 0.05, len(observed))
    shared = 0.025
    predicted = observed + difference
    predicted[3] = np.nan
    valid = np.isfinite(predicted)
    covariance = np.full((valid.sum(), valid.sum()), shared**2)
    np.fill_diagonal(covariance, sigma[valid]**2)
    score = core.validation_target_residuals(target, predicted, common_sigma=shared)
    assert score[3] >= 100
    assert score[valid] @ score[valid] == pytest.approx(difference[valid] @ np.linalg.solve(covariance, difference[valid]))
    with pytest.raises(ValueError, match="prediction shape"):
        core.validation_target_residuals(target, 1.0)
    with pytest.raises(ValueError, match="shared read-off error"):
        core.validation_target_residuals(target, np.nan, common_sigma=float(max(sigma) * 2))


def test_distinct_small_physical_inputs_have_distinct_predictions():
    parameter = core.Param("cap_f", None, 1e-15, 9e-15, 2e-15)
    problem = core.Problem("capacitor", "linear", [parameter], [TARGETS["CAL-7"]],
                           lambda theta: {"CAL-7": theta["cap_f"] * 1e15})
    assert problem.cache_fit_predictions({"cap_f": 2e-15})["CAL-7"] == pytest.approx(2.0)
    assert problem.cache_fit_predictions({"cap_f": 7e-15})["CAL-7"] == pytest.approx(7.0)
    assert problem.cache_fit_predictions({"cap_f": 2e-15})["CAL-7"] == pytest.approx(2.0)
    assert problem.n_evals == 2
    fit = core.solver_fit_parameters(problem)
    assert fit.theta["cap_f"] * 1e15 == pytest.approx(7.6)
    held = core.assembly_conditional_problem(problem, {"cap_f": 2e-15})
    fixed = core.solver_fit_parameters(held, extra_starts=2)
    assert fixed.theta == {} and fixed.chi2 == pytest.approx(56.0**2)


def test_aic_differences_use_the_lowest_aic_fit():
    from dataclasses import replace
    fit = core.solver_fit_parameters(_linear_problem())
    flexible = replace(fit, hypothesis="two parameters", theta={"a": 0.0, "b": 1.0}, chi2=1.0)
    simple = replace(fit, hypothesis="one parameter", theta={"a": 0.0}, chi2=1.5)
    comparison = core.validation_compare_hypotheses("example", [flexible, simple])
    by_name = {r["hypothesis"]: r for r in comparison.rows}
    assert comparison.best == "two parameters"
    assert by_name["one parameter"]["delta_aic"] == 0
    assert by_name["two parameters"]["delta_aic"] == pytest.approx(1.5)


def test_drive_summary_uses_the_measured_crossing_and_target_tolerance():
    """A target on the first measured point counts. A missing scan point must not be bridged."""
    from mrm.calibration.fitting.devices import _assembly_modulation_scan_summary, _helper_first_drive_crossing
    rows = [{"swing_pp_v": x, "reloma_db": y, "depth": 2*x, "eff_scale": 1.0, "level_convention": "centered"}
            for x, y in [(0.5, -5.0), (1.0, -4.0), (2.0, -2.0)]]
    assert _helper_first_drive_crossing(rows, "swing_pp_v", -5.0) == (0.5, 1.0, -2.0)
    summary = _assembly_modulation_scan_summary({"rows": rows}, -3.0, 0.4)
    assert summary["centered_swing_v"] == pytest.approx(1.5)
    assert summary["centered_swing_v_tolerance_edge"] == pytest.approx(1.3)
    rows[1]["reloma_db"] = math.nan
    assert _helper_first_drive_crossing(rows, "swing_pp_v", -4) == (None, None, -2.0)


def test_parameter_range_counts_gaps_after_combining_physical_hypotheses():
    """An allowed second hypothesis can fill a gap in the first hypothesis's confidence interval."""
    from dataclasses import replace
    from mrm.calibration.fitting.decisions import _validation_parameter_range
    from mrm.calibration.profiles import helper_profile_regions
    problem = _linear_problem(hi=20)
    fit = core.solver_fit_parameters(problem)
    profile = solver_parameter_profile(problem, fit, "x", n_grid=7)
    grid = np.arange(7.0)
    islands = np.array([2., 0., 2., 2., 2., 0., 2.])
    bridge = np.array([2., 1., 0., 0., 0., 1., 2.])
    assert helper_profile_regions(grid, islands, 1) == [[0.5, 1.5], [4.5, 5.5]]
    p1 = replace(profile, grid=grid.tolist(), chi2=islands.tolist(), threshold=1, interval=[0.5, 5.5], n_components=2)
    p2 = replace(profile, grid=grid.tolist(), chi2=bridge.tolist(), threshold=1, interval=[1., 5.], n_components=1)
    fits = {"a": fit, "b": fit}
    assert _validation_parameter_range(problem.params[0], {"a": p1}, fits, set())["components"] == 2
    result = _validation_parameter_range(problem.params[0], {"a": p1, "b": p2}, fits, set())
    assert result["components"] == 1 and result["calibrated"]
