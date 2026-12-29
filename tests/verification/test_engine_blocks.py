"""Experiment trajectories must be independent of the recording and scoring block boundaries."""
from __future__ import annotations

import warnings

import numpy as np
import pytest

from mrm import params
from mrm.sim import runner
from mrm.sim.metrics import RecordSpec

RECORDS = [RecordSpec("detuning_m", 25, "mean"), RecordSpec("monitor_code", 25, "last"),
           RecordSpec("heater_code", 25, "last")]       # every 25 ticks


@pytest.fixture(scope="module")
def cfg():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return params.io_load_device("lightmatter_2026_eight_ring_transmitter")


def _run(cfg, controller="pi_lock_c", **kw):
    """A 4 ms nominal run from the locked steady state at one step per tick. Keyword arguments override the run
    options. res.split_warnings lists the ScoreSplitWarning messages."""
    opts = dict(duration_s=4e-3, uncertainty="nominal", variation="off", heater_code="locked_steady_state", settle=True,
                record=RECORDS)
    opts.update(kw)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        res = runner.physics_run_scenario(cfg, controller, None, **opts)
    res.split_warnings = [str(x.message) for x in w if issubclass(x.category, runner.ScoreSplitWarning)]
    return res


def _assert_same_run(a, b, metrics=True):
    """Assert bit-identical traces, substep counts and final detuning (and the main metrics if metrics is true)."""
    for key in a.trace:
        np.testing.assert_array_equal(a.trace[key]["value"], b.trace[key]["value"], err_msg=key)
    for key in ("max_abs_detuning_pm", "rms_detuning_pm", "mean_detuning_pm", "heater_energy_j") if metrics else ():
        np.testing.assert_array_equal(a.metrics[key], b.metrics[key], err_msg=key)
    np.testing.assert_array_equal(a.diagnostics["substeps"], b.diagnostics["substeps"])
    np.testing.assert_array_equal(a.truth_final.fields["detuning_m"], b.truth_final.fields["detuning_m"])


@pytest.mark.parametrize("controller", ["pi_lock_c", None], ids=["compiled", "open_loop"])
def test_results_do_not_depend_on_chunk_ticks(cfg, controller):
    ref = _run(cfg, controller)
    for chunk in (13, 777):
        res = _run(cfg, controller, chunk_ticks=chunk)
        _assert_same_run(ref, res)
        assert res.manifest_inputs["chunk_ticks"] == chunk
    assert ref.manifest_inputs["chunk_ticks"] == 100_000


def test_score_split_keeps_the_trajectory(cfg):
    ref = _run(cfg)
    for split in (2e-3, 2.003e-3):
        other = _run(cfg, score_from_s=split)
        _assert_same_run(ref, other, metrics=False)
        assert other.manifest_inputs["score_from_tick"] == round(split * 1e6)
        assert not other.split_warnings


def test_run_rejects_the_retired_multi_tick_policy(cfg):
    with pytest.raises(ValueError, match="every plant tick"):
        _run(cfg, substep_policy="auto")
