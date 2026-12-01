"""Keep a replay tied to the case, world and time windows in its saved trace."""
import json

import h5py
import numpy as np
import pytest

from webviz.export_run import read_world


@pytest.fixture
def saved_run(tmp_path):
    case = {"manifest_inputs": {"batch": 2, "n_rings": 2, "duration_s": 0.0002, "score_from_s": 0.0001,
                                "dt_s": 1e-6, "scenario": "static", "controller": None,
                                "metrics_settings": {"lock_reference": "line"}},
            "meta": {"first_world": 2}}
    manifest = {"run_id": "run-1", "experiment_hash": "1234", "name": "two worlds",
                "cases": {"bank/worlds": case, "unrecorded": case}}
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    with h5py.File(tmp_path / "trace.h5", "w") as handle:
        handle.attrs.update(schema="mrm.trace/1", run_id="run-1", experiment_hash="1234")
        trace = handle.create_group("trace/bank|worlds/reloma@100:mean")
        trace["t_s"] = [1e-4, 2e-4]
        trace["value"] = np.array([[[0.1, 0.2], [0.3, 0.4]], [[0.5, 0.6], [0.7, np.nan]]])
        handle["metrics/bank|worlds/mean_reloma"] = [[0.5, 0.6], [0.7, np.nan]]
    return tmp_path


def test_world_slice_preserves_hdf5_times_ring_order_and_missing_values(saved_run):
    replay = read_world(saved_run, "bank/worlds", 1)
    assert replay["channels"]["reloma@100:mean"] == {"t_s": [1e-4, 2e-4], "value": [[0.3, 0.4], [0.7, None]]}
    assert replay["metrics"]["mean_reloma"] == [0.7, None]
    assert (replay["case"], replay["first_world"], replay["world"]) == ("bank/worlds", 2, 1)


def test_replay_refuses_ambiguous_cases_missing_traces_and_mixed_files(saved_run):
    for case, world, message in [(None, 0, "choose --case"), ("unrecorded", 0, "no trace"),
                                 ("bank/worlds", -1, "case-local"), ("bank/worlds", 2, "case-local")]:
        with pytest.raises(ValueError, match=message):
            read_world(saved_run, case, world)
    with h5py.File(saved_run / "trace.h5", "r+") as handle:
        handle.attrs["run_id"] = "another run"
    with pytest.raises(ValueError, match="disagree on run_id"):
        read_world(saved_run, "bank/worlds", 1)


def test_replay_reads_window_ber_only_when_a_window_and_traffic_exist(saved_run):
    """Historical runs can store a numerical zero for windows that supplied no error evidence."""
    with h5py.File(saved_run / "trace.h5", "r+") as handle:
        metrics = handle["metrics/bank|worlds"]
        metrics["ber_windows"] = [[0, 1], [1, 2]]
        metrics["bits"] = [[500, 0], [500, 500]]
        metrics["max_window_ber"] = [[0.0, 0.0], [0.0, 0.125]]
    first = read_world(saved_run, "bank/worlds", 0)
    second = read_world(saved_run, "bank/worlds", 1)
    assert first["metrics"]["max_window_ber"] == [None, None]
    assert second["metrics"]["max_window_ber"] == [0.0, 0.125]
